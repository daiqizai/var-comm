# Independent Auditor E — Historical and resource audit

**Audit date:** 2026-12-27  
**Workspace root:** `$SEMCOM_DATA_ROOT`

All paths below are relative to this exact root unless explicitly identified as external dependencies. I performed read-only inspection, including CPU-side dataset identity checks. No files were modified, no GPU jobs were launched, and the excluded concurrent workspace was left untouched.

## Executive verdict

**Round 1 should treat the established image benchmarks as development data.** Several nominally independent evaluation sets share substantial numbers of images, including between experiments described as blind tests.

The strongest findings are:

| Finding | Independently checked result | Consequence |
|---|---:|---|
| ImageNet-Clean300 versus Ext400 | **300/300 identical images** | Clean300 is a filtered subset of an extensively used benchmark. |
| Previous calibration48 versus Ext400 | **17/48** | Prior calibration exposure. |
| Previous calibration48 versus Test500 | **31/48** | Together, Ext400 and Test500 contain the entire calibration set. |
| Prior selection32 versus Ext400/Test500 | **8 + 24** | Both evaluation banks have previous selection exposure. |
| Previous validation256 versus Ext400/Test500 | **100 + 156** | All 256 earlier validation images reappear. |
| Tier12 Round 3 versus Round 2B | **120 identical test-image hashes** | The entire COCO component of the new blind test was previously evaluated. |
| Tier12 OpenImages80 versus Track C OpenImages60 | **60 shared IDs** | The smaller set is contained in the larger set. |
| COCO100 versus Route B COCO200 | **100/100 shared IDs** | Cross-project benchmark reuse. |
| Resized640 versus COCO train2017 | **117,797 shared IDs** | Resized640 is unsuitable as an independent external dataset. |
| Resized640 versus OpenImages positive | **48,000/48,000 shared IDs** | Complete source reuse. |
| UAP Phase 1 train versus test | **0 exact pixel matches** | No exact training/test duplication detected within this particular split. |

Evidence paths and verification methods appear in Section 2.

**Recommendation:** Require a new, immutable confirmation registry before approving Round 1 experiments. Existing benchmarks remain valuable for reproducing historical results, developing prototypes, and eliminating weak hypotheses.

---

# 1. Historical projects, branches and worktrees

## 1.1 Repository topology

The main repository's historical documentation does not describe the present filesystem topology completely. Multiple independent repositories and linked Git worktrees now exist.

| Project directory | Checked-out branch | Relationship |
|---|---|---|
| `code/VAR_COMM` | `codex/nestcom-rd-transfer-20261106` | Main historical repository |
| `code/VAR_COMM.dir2-swinjscc-mismatch-v1` | `codex/dir7-fas-persist-impulse-v1` | Separate repository containing Directions 2–7 |
| `code/VAR_COMM.tracka-swin-oma-flow-v1` | `tracka/swin-oma-flow-v1` | Linked to Direction 2 repository |
| `code/VAR_COMM.routeB-swin-nq` | `codex/routeB-swin-nq-uclr` | Separate repository |
| `code/VAR_COMM.kronecker-rae-bridge` | `codex/kronecker-rae-bridge` | Separate repository |
| `code/VAR_COMM.nr-soft-ddcm` | `codex/nr-soft-ddcm` | Separate repository |
| `code/var-comm-l1l2-semcom-lab` | `feat/l1-l2-generative-channel-adaptive` | Linked main worktree |
| `code/var-comm-tier12-lab` | `feat/tier12-ai-channel-lab-20261227` | Linked main worktree |
| `code/var-comm-trackA-orthoroute` | `feat/trackA-orthoroute-diffmimo` | Linked main worktree |
| `code/var-comm-trackB-matryoshka` | `feat/trackB-kappa-matryoshka-mimo` | Linked main worktree |
| `code/var-comm-trackC-adardp` | `feat/trackC-deep-adardp-jscc` | Linked main worktree |
| `code/var-comm-5gnr-hda-genbc` | `feat/5gnr-hda-genbc` | Separate repository |
| `code/var-comm-const2d-dualpath-qam` | `feat/const2d-dualpath-qam` | Separate repository |
| `code/var-comm-ofdm-burst-jscc` | `feat/ofdm-burst-jscc` | Separate repository |
| `code/var-comm-semcom-lead-20261227` | `explore/semcom-lead-20261227` | Current lead workspace |

**Evidence:** Each standalone repository's `.git/HEAD`, each linked worktree's `.git` pointer, and the corresponding `code/VAR_COMM/.git/worktrees/<worktree-name>/HEAD` or `code/VAR_COMM.dir2-swinjscc-mismatch-v1/.git/worktrees/VAR_COMM.tracka-swin-oma-flow-v1/HEAD`.

Additional branch evidence is in `code/VAR_COMM/.git/packed-refs` and `code/VAR_COMM.dir2-swinjscc-mismatch-v1/.git/refs/heads/codex/`.

The latter contains separate historical refs for Swin mismatch V1/V2, blind CSI-free V3, universal blind V4, Directions 3–7, multirate reconstruction, NeST transfer and SP-NeST.

### Evidence-path shorthand

To keep the inventory readable, the following prefixes expand to exact directories under the workspace root.

| Prefix | Exact directory |
|---|---|
| `V/` | `code/VAR_COMM/` |
| `D/` | `code/VAR_COMM.dir2-swinjscc-mismatch-v1/` |
| `A/` | `analysis/` |
| `T/` | `code/var-comm-tier12-lab/` |
| `L/` | `code/var-comm-l1l2-semcom-lab/` |
| `S/` | `l1_l2_story_ideas_verify_20261226/` |
| `E/` | `external_l1_l2_parallel_verify_20261226/` |
| `O/` | `l1_l2_img_video_overnight_20261226/` |
| `R/` | `var_comm_runtime_20261010/` |
| `P/` | `public_vision_datasets/` |
| `B/` | `code/VAR_COMM.routeB-swin-nq/` |
| `F/` | `code/VAR_COMM.tracka-swin-oma-flow-v1/experiments/tracka-swin-oma-flow-20261221/` |
| `U/` | `analysis/uap_mimo_jscc_phase1_twc_20261207/data/` |
| `M/` | `analysis/semtrack_mimo_jscc_20261208/review_v32_20261208/` |

Outcome labels refer to the recorded experimental finding. Positive outcomes have not been reproduced in this audit.

## 1.2 Deduplication map — VAR, generative communication and recent L1/L2 work

| Project / directory | Modality / object | Intervention variable | Core phenomenon or claim | Outcome | Exact evidence file |
|---|---|---|---|---|---|
| `V/`, September legacy VAR | Image, discrete multiscale tokens | Decoder-only repair, adaptive scales, wireless token protection | Earlier VAR communication experiments already covered these mechanisms | Archived | `V/historical_sources.json` |
| `V/`, WeTok and latent enhancement | Image latent | Re-encoding, innovation vectors, sender/receiver adaptation | Existing causal and matched-control research lineage | Archived | `V/LITERATURE.md`, `V/EXPERIMENTS.md` |
| `V/`, token efficiency | Image tokens | Prefix length, learned continuous transmission, protection and budget | Extensive P1024/2048/3060 calibration and checkpoint selection | Archived | `V/RESEARCH_STATUS.md` |
| `V/`, prior-aware UEP | Image token groups | Prior-conditioned MCS and LDPC protection | Actual-link study completed, extension stopped | Archived | `V/RESEARCH_STATUS.md` |
| `V/`, raw64 and entropy | Image, digital source packets | RAW64, grouped transmission, partial entropy decoding | PSNR and semantic/perceptual metrics trade off across SNR and baselines | Archived | `V/EXPERIMENTS.md` |
| `V/`, NeST-Com | Image, nested residual representation | Prefix granularity, source coding, calibration, decoder | Extensive shared-budget and Kodak supplementary work | Archived | `V/experiments/nestcom-unified-calibration-20261103/README.md` |
| `V/`, 640M multirate reconstruction | Image source codec | Learned rate allocation and multirate reconstruction | Gains at 512–1024 bits, regression at 3072 bits and above | Negative at high rate | `V/RESEARCH_STATUS.md`, lines 51–55 |
| `V/`, RD transfer | VAR/NeST image codec | Soft rate objective and 5,000-step adaptation | +1.334/+1.105/+0.883/+0.755 dB at four budgets, perceptual/semantic regressions | Positive, bounded | `V/RESEARCH_STATUS.md`, `V/PROGRESS.md` |
| `D/`, V1–V4 | SwinJSCC | CSI mismatch, stale feedback, blind estimation, finite QAM | Receiver adaptation versus transmitter adaptation, in-band reference recovery | Archived | `A/var_comm_directions_20261123/README_zh.md`, `A/var_comm_overloaded_semsic_20261124/ARCHIVE_zh.md` |
| `D/`, Direction 3 | MIMO image JSCC | In-band reference, packet layout, early stopping | Spatial multiplexing and progressive delivery | Archived | `D/experiments/dir3-mimo-holorate-20261121/FINAL_REPORT_DIR3_MIMO_HOLORATE.md` |
| `D/`, Direction 4 | RF and overloaded uplink | One-bit front end, gain control, NOMA joint reception | Weak-user benefits and RF constraints | Archived | `D/experiments/dir4-rf1bit-noma-20261122/FINAL_REPORT_DIR4_RF1BIT_NOMA.md` |
| `D/`, Direction 5 | High-Doppler and generative images | OTFS/training interaction, codebook correction | Matched training helps high Doppler, early codebook correction contributes little | Archived | `D/experiments/dir5-otfs-genvar-20261122/FINAL_REPORT_DIR5_OTFS_GENVAR.md` |
| `D/`, Direction 6 | Image JSCC | 2D spreading, Bayesian VAR completion, four-user SIC | Burst robustness, perceptual tradeoff, interference replicas | Archived | `D/experiments/dir6-matched-breakthroughs-20261123/FINAL_REPORT_DIR6_MATCHED_BREAKTHROUGHS.md` |
| `D/`, Direction 7 | Image wireless adaptation | Fluid antenna selection, delayed feedback, impulse suppression | Benefits depend strongly on matched classical controls | Archived | `D/experiments/dir7-fas-persist-impulse-20261124/FINAL_REPORT_DIR7_FAS_PERSIST_IMPULSE.md` |
| `B/`, Swin-NQ | Quantized image JSCC | Uncertainty-conditioned latent refinement and soft demapping | Clean overhaul favors residual refinement without flow | Positive, bounded | `B/results/routeB_swin_nq_uclr_20261221/clean_tables_auto.md` |
| `F/`, Swin-OMA-Flow | Image JSCC | Multiple-amplitude probing, widely linear estimation, flow refinement | Direct one-step refiner slightly outperforms two-step flow | Negative for flow necessity | `F/FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md` |
| `O/` | Image and video | Precision fusion, hallucination persistence, abstention, second-pass repair | Multiple Stage-0 experiments and calibrated follow-ups | Unverified overall | `O/results/pilot_a_image_results.json`, `O/results/pilot_b_video_results.json`, `O/results/pilot_c_second_pass_audit.json` |
| `S/`, initial six | Image, video, visual-text | Anytime conformal stopping, butterfly tokens, text assistance, regret feedback | Three directions prioritized, one restricted, two rejected | Positive / Negative | `S/REPORT_GOOD_STORY_zh.md` |
| `S/`, communications follow-up | Image wireless | Burst mitigation, HDA broadcast, QAM topology, UEP and macro-diversity | Selected three paper directions | Positive, exploratory | `S/REPORT_COMSOC_TWC_JSAC_zh.md`, `S/PARALLEL_3PAPERS_TWC_JSAC_REPORT_zh.md` |
| `code/var-comm-ofdm-burst-jscc` | OFDM image JSCC | Gaussianization and pre-FFT MAD-Bayes suppression | Heavy-tailed latents explain severe clean-link damage from direct despiking | Positive, bounded | `code/var-comm-ofdm-burst-jscc/README.md` |
| `code/var-comm-5gnr-hda-genbc` | Generative broadcast | Superposed digital/analog layers, CRC-gated SIC | Reported gains over optimized orthogonal splitting | Positive, reported | `code/var-comm-5gnr-hda-genbc/README.md` |
| `code/var-comm-const2d-dualpath-qam` | Discrete VQ | QAM geometry, context versus reconstruction demapping | Codebook topology affects posterior norm and reconstruction | Positive, reported | `code/var-comm-const2d-dualpath-qam/README.md` |
| `E/` | Diffusion, RAE and video | Soft trajectory decoding, covariance alignment, VGGT and mixed flow | Two tracks promoted, VGGT and unconditional mixed-flow tracks dropped | Positive / Failed | `E/README.md` |
| `code/VAR_COMM.nr-soft-ddcm` | Generative image, NR | Signed Hadamard innovations, failed-block posterior, one-bit protection and HARQ | Soft information can survive packet CRC failure | Positive, reported | `code/VAR_COMM.nr-soft-ddcm/README.md`, `code/VAR_COMM.nr-soft-ddcm/paper/paper_body.tex` |
| `code/VAR_COMM.kronecker-rae-bridge` | RAE recognition and reconstruction | Spatial-spectral staircase, covariance-matched conditional flow | At 4 dB/4096 symbols, reported 56.5% decoder-free Top-1 and 0.477 LPIPS | Positive, bounded | `code/VAR_COMM.kronecker-rae-bridge/README.md` |
| `L/`, Wave 1 | Image JSCC | ShellCSI and common-fade grouping | Both failed their preregistered screens | Failed | `L/docs/wave1_empirical_summary.md` |
| `L/`, Waves 2–3 | Image MIMO and generation | AdaRDP gates, prefix ordering, subband routing | Routing and ordered prefixes survived several controls | Positive / Negative | `L/docs/wave2_empirical_summary.md`, `L/docs/wave3_empirical_summary.md` |
| `code/var-comm-trackA-orthoroute` | Diffusion MIMO | Orthogonal basis, power equalization, receiver choice | Equalization changes PSNR by −0.174 dB for Wiener and +0.578 dB for DDIM | Positive | `code/var-comm-trackA-orthoroute/papers/trackA_orthoroute_diffmimo/REPORT_zh.md` |
| `code/var-comm-trackB-matryoshka` | Image MIMO | Spectral-entropy feedback and nested packet training | Two-bit feedback is competitive under varying rank, with low-rank and LPIPS exceptions | Positive, bounded | `code/var-comm-trackB-matryoshka/papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md` |
| `code/var-comm-trackC-adardp` | Generative image JSCC | Context-aware spatial gates, phase uncertainty | Weak-region LPIPS gains coexist with increasing MSE and phase-induced hallucination | Positive / Negative | `code/var-comm-trackC-adardp/papers/trackC_context_adardp/REPORT_zh.md` |
| `T/`, VecFlow | Generative latent | Vector diffusion time under four-band fading | +0.575 dB and −0.0200 LPIPS over scalar mean-time decoding | Positive | `T/tracks/track1_vecflow/report.md` |
| `T/`, MomentMAC | Two-image uplink | Collision moments and structured unmixing | Lost all 24 cells to equal-energy TDMA | Failed | `T/docs/REPORT_TIER12_GOOD_STORY_zh.md` |
| `T/`, CopulaPilot | Frozen image codec | Cross-block statistical dependence | Better than marginal pilot inference, worse than cycle consistency | Negative as flagship | `T/tracks/track3_copulapilot/codex_summary.md` |
| `T/`, AliasBit | Discrete extreme compression | Risk-optimal bit partitions | Lost 54/54 cells to continuous regression | Failed | `T/docs/REPORT_TIER12_GOOD_STORY_zh.md` |
| `T/`, CodecPilot | Blind phase recovery | Codec self-projection and phase search | +6.45 dB continuous-phase result, subsequent generalization has limits | Positive, bounded | `T/tracks/track5_codecpilot_clincher/codex_summary.md`, `T/papers/codec_phase_reference/r2b_generalization/summary.md` |

**Important historical distinction.** `V/historical_sources.json` explicitly records a report-copy operation dated September 6. Runtime code, models and datasets were not migrated in that operation. Its archived source paths do not establish current availability.

`V/AGENTS.md` also explicitly distinguishes synthetic engineering tests from real-model acceptance and prohibits unsent receiver-side information. Those are important historical protocol constraints.

## 1.3 Additional analysis and system-level projects

| Project / directory | Modality / intervention | Finding | Outcome | Exact evidence |
|---|---|---|---|---|
| `A/var_comm_direction_followups_20261123` | Matched image communication controls | Prioritized 4B, V1/V2 and 5A | Archived | `A/var_comm_direction_followups_20261123/README_zh.md` |
| `A/var_comm_progress_review_20261124` | Directions 6–7 review | Common500 and Kodak across both families | Archived | `A/var_comm_progress_review_20261124/README_zh.md` |
| `A/var_comm_adaptive_feedback_20261123` | Feedback and digital adaptation | 37,728 frames across two existing source banks | Archived | `A/var_comm_adaptive_feedback_20261123/statistics.json` |
| `A/var_comm_overloaded_semsic_20261124` | Three/four-user interference replicas | Lowest residual energy did not imply best reconstruction | Positive | `A/var_comm_overloaded_semsic_20261124/REPORT_zh.md` |
| `A/var_comm_pnoma_matched_20261127` | Matched four-user PNOMA | PNOMA wins simultaneous weak-user quality and latency | Negative for SemSIC supremacy | `A/var_comm_pnoma_matched_20261127/REPORT_zh.md` |
| `A/var_comm_replica_routing_20261127` | Receiver computation budget | Three-iteration interference cancellation and limited RGB calls | Archived | `A/var_comm_replica_routing_20261127/REPORT_zh.md` |
| `A/var_comm_inband_image_review_20261127` | In-band estimation | Joint channel, reliability and scale recovery | Archived | `A/var_comm_inband_image_review_20261127/README_zh.md` |
| `A/var_comm_inband_image_frontiers_20261128` | Same-frame blind estimation | Six mechanisms and an outcome-triggered follow-up on reused test images | Archived | `A/var_comm_inband_image_frontiers_20261128/README_zh.md` |
| `A/var_comm_inband_followup_20261129` | Random access and weak users | Complete ShiftRx comparison remained conditional on obtaining the reference implementation | Unverified | `A/var_comm_inband_followup_20261129/release_docs/README_zh.md` |
| `A/var_comm_shiftrx_method_20261129` | Digital shifted soft receiver | Shift improves receiver, conventional pilot receiver still wins | Negative against strong control | `A/var_comm_shiftrx_method_20261129/release_docs/README_zh.md` |
| `A/var_comm_sameframe_users_20261130`, `A/var_comm_weak_gallery_20261130` | Multiuser visual evidence | Gallery restoration and examples | Archived | `A/var_comm_sameframe_users_20261130/restore/receipt.json`, `A/var_comm_weak_gallery_20261130/restore_all/receipt.json` |
| `A/var_comm_weak_matched_20261130` | Matched weak-user PHY | 6,000 events, 3,000 frames, zero training steps | Archived | `A/var_comm_weak_matched_20261130/physical/complete.json` |
| `A/var_comm_pilotfree_reliability_20261201` | Pilot-free reliability | Train1000, validation selection, Common500 | Archived | `A/var_comm_pilotfree_reliability_20261201/result/complete.json` |
| `A/var_comm_causal_retransmit_20261201` | Causal feedback | 500 images and 16,000 logical quality events | Archived | `A/var_comm_causal_retransmit_20261201/result/complete.json` |
| `A/var_comm_causal_bottleneck_oracle_20261201` | Oracle upper bounds | 128 selected sources, reused physical events | Archived | `A/var_comm_causal_bottleneck_oracle_20261201/result/complete.json` |
| `A/var_comm_causal_bottleneck_shuffle_20261201`, `_shuffle_v2_20261201` | Interleaving | V2 completed 12,000 events on 500 sources | Archived | `A/var_comm_causal_bottleneck_shuffle_20261201/protocol.json`, `A/var_comm_causal_bottleneck_shuffle_v2_20261201/result/complete.json` |
| `A/dir2_fast_official_20261204` | Public ordered prefixes | Narrow-rate advantage, native full-width result −0.164 dB | Positive / Negative | `A/dir2_fast_official_20261204/REPORT_zh.md` |
| `A/dir2_baseline_audit_20261205` | Frozen Swin channel ordering | Official nested selection reproduced in 72/72 Kodak combinations | Negative for index-saving novelty | `A/dir2_baseline_audit_20261205/BASELINE_AUDIT_zh.md` |
| `A/dir2_codec_alternatives_20261206` | Shared latent rotations | One index set per width across 384 images | Negative for adaptive-index premise | `A/dir2_codec_alternatives_20261206/interpretation_zh.md` |
| `A/dir2_causal_video_binning_20261207` | Video and causal reference | Earlier causal-video and HD confirmation work | Archived | `A/dir2_causal_video_binning_20261207/experiment8_zh.md`, `A/dir2_causal_video_binning_20261207/hd_confirmation_zh.md` |
| `A/semtrack_mimo_jscc_20261208` | MIMO tracking and image semantics | External cohort and CSI tracking experiments | Archived | `A/semtrack_mimo_jscc_20261208/README_AND_REPORT_zh.md` |
| `mimo-jscc-csit-20261210` | Spatial-statistics prediction | +0.79 dB versus latest observation, +0.006 dB versus classical likelihood | Negative against strong baseline | `mimo-jscc-csit-20261210/REPORT_zh.md` |
| `camp_jscc_channel_adapt_20261214` | MIMO image broadcast | Subband precision, heterogeneous rank and interference | Positive, bounded | `camp_jscc_channel_adapt_20261214/REPORT_zh.md` |
| `semcom_channel_adapt_ideas_20261215` | Six proposal families | SAR-HARQ, NP-APT, Peak-SemGAMP, HO-SemEq, Kalman-VOAMP, NL-SemIndex | Unverified where unexecuted | `semcom_channel_adapt_ideas_20261215/IDEA_BANK_AND_EXECUTION_PLAN_zh.md` |
| `np_apt_transport_gate_20261215` | Posterior transport | Synthetic success, real-image gate failed | Failed | `np_apt_transport_gate_20261215/REPORT_STAGE0_zh.md` |
| `sar_harq_digital_gate_20261215` | Semantic retransmission | +0.3922 dB against B4 on Test500 | Positive | `sar_harq_digital_gate_20261215/REPORT_STAGE0_zh.md` |
| `cm_sar_harq_jsac_20261215` | Nonlinear incremental redundancy | +0.0752 dB versus linear B4b, −0.0593 dB versus one-shot B5 | Negative for system superiority | `cm_sar_harq_jsac_20261215/REPORT_JSAC_zh.md` |
| `sdoamp_semantic_20261217` | Image recognition over broadcast | Top-1 evaluation protocol and external baseline gates | Unverified | `sdoamp_semantic_20261217/PROTOCOL.md` |
| `A/prior_override_20261225` | Historical semantic memory | Retaining eight candidates mitigates top-1 history ambiguity | Positive | `A/prior_override_20261225/report.md` |
| `A/receiver_memory` | Video and wearable temporal queries | History timing, causal queries, packet scheduling and cross-subject transfer through at least round 97 | Positive / Negative | `A/receiver_memory/STATE.md`, `A/receiver_memory/20261227_result97/paper.md` |

### SD-OAMP and video lineages

These projects should be deduplicated as longitudinal research programs.

| Project | Intervention and outcome | Exact evidence |
|---|---|---|
| `twc_sdoamp_jscc_20261210` | SD-OAMP-Fast, diversity/multiplexing broadcast | `twc_sdoamp_jscc_20261210/sdoamp_jscc_twc_complete_report_zh.md` |
| `twc_sdoamp_jscc_v4_20261212` | Port orientation and minimax pairing | `twc_sdoamp_jscc_v4_20261212/paper/conclusion.tex` |
| `twc_sdoamp_jscc_v5_20261213` | Seven-state improvement and twelve-state schedules | `twc_sdoamp_jscc_v5_20261213/paper/conclusion.tex` |
| `twc_sdoamp_jscc_v6_20261214` | Unitary cycling and projective-frame formulation | `twc_sdoamp_jscc_v6_20261214/paper/sec6_conclusion.tex` |
| `twc_sdoamp_jscc_v7_20261214` | General-spectrum converse and schedule | `twc_sdoamp_jscc_v7_20261214/paper/sec6_conclusion.tex` |
| `twc_sdoamp_jscc_story_20261216` | Revised framing of fixed-spectrum missing observations | `twc_sdoamp_jscc_story_20261216/paper/sec6_conclusion.tex` |
| `twc_sdoamp_jscc_revision_20261217` | Revised minimax and experimental claims | `twc_sdoamp_jscc_revision_20261217/paper/sec6_conclusion.tex` |
| `h264_mimo_semvideo_20261215` | **Failed.** Outline side stream −0.83 dB versus neural control | `h264_mimo_semvideo_20261215/REPORT_PLAIN_zh.md` |
| `h264_mimo_eass_v2_20261215` | **Failed.** +0.41 dB mobile, approximately −0.58 dB blockage | `h264_mimo_eass_v2_20261215/REPORT_PLAIN_zh.md` |
| `mimo_semvideo_driftfree_20261215` | **Failed.** +0.150 dB versus parameter-matched control, below 0.8 dB gate | `mimo_semvideo_driftfree_20261215/REPORT_PLAIN_zh.md` |
| `dualcodec_mimo_semvideo_final_20261215` | **Mixed.** HEVC recovery loses to optical-flow baseline | `dualcodec_mimo_semvideo_final_20261215/REPORT_PLAIN_zh.md` |
| `dualcodec_mimo_semvideo_v4_jsac_20261215` | **Negative.** Real reference recovery +0.116 dB with CI crossing zero | `dualcodec_mimo_semvideo_v4_jsac_20261215/REPORT_PLAIN_zh.md` |
| `dualcodec_mimo_semvideo_v5_breakthrough_20261215` | **Positive.** Repair allocation +1.13/+1.11 dB during blockage | `dualcodec_mimo_semvideo_v5_breakthrough_20261215/REPORT_PLAIN_zh.md` |
| `dualcodec_mimo_semvideo_v6_qobmc_jsac_20261215` | **Positive.** Blockage +1.045/+1.141 dB at 768 RE | `dualcodec_mimo_semvideo_v6_qobmc_jsac_20261215/REPORT_PLAIN_zh.md` |
| `dualcodec_mimo_semvideo_paper_jsac_20261215` | Manuscript packaging | `dualcodec_mimo_semvideo_paper_jsac_20261215/sections/conclusion.tex` |
| `dualcodec_mimo_semvideo_v7_twc_20261216` | **Failed acquisition.** All 26 entries in inspected Xiph120 manifest contain errors | `dualcodec_mimo_semvideo_v7_twc_20261216/results/xiph120_manifest.json` |
| `semvideo_dual_pilot_20261216` | Digital dual-stream and neural video pilots | `semvideo_dual_pilot_20261216/route2_digital_dualstream/summary.md`, `semvideo_dual_pilot_20261216/route3_neural_dcvc/summary.md` |
| `s2_wnvc_twc_flagship_20261216` | State synchronization and reference failure | `s2_wnvc_twc_flagship_20261216/paper_twc/REPORT_PLAIN_zh.md` |
| `s2_plh_r1_flagship_20261216` | Progressive delivery and interruption reduction | `s2_plh_r1_flagship_20261216/paper_r1/REPORT_R1_zh.md` |
| `s2_plh_r2_flagship_20261216` | Progressive reference safety and continuity/quality tradeoff | `s2_plh_r2_flagship_20261216/paper_r2/REPORT_R2_zh.md` |

## 1.4 Major negative results and dead ends

The following are particularly important rejection precedents for Round 1.

| Hypothesis | Decisive evidence | Audit disposition |
|---|---|---|
| Better channel-power estimation should improve reconstruction | ShellCSI passed **0/99** cells. Extra pilot beat learned fusion by 1.848 dB at the highlighted operating point. `L/docs/wave1_empirical_summary.md` | Reject simple power-only extensions |
| Common fading preserves semantic structure | **0/240** distinct settings passed. `L/docs/wave1_empirical_summary.md` | Reject without materially different mechanism |
| Structured collision receiver beats conventional access | MomentMAC lost **24/24** to equal-energy TDMA by 2.4–3.1 dB. `T/docs/REPORT_TIER12_GOOD_STORY_zh.md` | Mandatory orthogonal comparison |
| Better discrete alias handling solves extreme-rate compression | AliasBit lost **54/54** to continuous regression. Same evidence | Reject isolated discrete reformulations |
| Copula dependence is sufficient for blind synchronization | CopulaPilot 21.61 dB, cycle consistency 25.89 dB. `T/tracks/track3_copulapilot/codex_summary.md` | Cycle consistency required |
| Spatially adaptive generation reliably improves perception at fixed fidelity | Original 5% LPIPS screen failed. Initial low-SINR DDIM worsened calibration LPIPS from 0.551 to 0.581. `L/docs/wave2_empirical_summary.md` | Preserve failed endpoint and exploratory retry |
| Flow integration is inherently necessary | Direct refinement slightly wins at lower latency. `F/FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md` | Parameter-matched one-step baseline required |
| Virtual SNR manipulation or training-free CLIP–DINO interoperability | Both explicitly rejected. `S/REPORT_GOOD_STORY_zh.md` | Exhausted unless assumptions change |
| Low-dimensional learned PHY controller | Learned power −0.006 dB, beam selection −0.024 dB, post-LMMSE FiLM −0.059 dB. `camp_jscc_channel_adapt_20261214/REPORT_zh.md` | Require equal-information analytical controls |
| Nonlinear HARQ dominates after overhead charging | Negative against B5. `cm_sar_harq_jsac_20261215/REPORT_JSAC_zh.md` | Charge feedback and opportunity costs |
| Same-frame neural shift is enough | Shift helps its own receiver, conventional receiver still wins. `A/var_comm_shiftrx_method_20261129/release_docs/README_zh.md` | Retain full classical receiver |
| High-capacity rate adaptation improves all budgets | ≥3072-bit regressions and perception degradation after RD transfer. `V/RESEARCH_STATUS.md` | Require complete rate and metric grids |

### Independent review of the December 1 no-mercy audit

I inspected the numerical JSON summaries directly.

| Audit | Matched comparison | Interpretation |
|---|---|---|
| Direction 6B, 1/512, Rayleigh 4 dB | Proposed Bayesian VAR 15.330 dB versus AR-off 15.919 dB | −0.589 dB attributable comparison |
| Direction 6B, 1/512, erasure OOD | Proposed 14.575 versus AR-off 15.362 | −0.787 dB |
| Direction 7A, Jakes 0 dB | Kriging 27.219 versus best measured anchor 27.055 | Incremental advantage approximately 0.164 dB |
| Direction 7A, mismatched cluster | Kriging 25.887 versus best measured anchor 26.009 | Advantage reverses |
| NeST, 1% outage cap, persistence 0.95 | Unconstrained feedback gives DINO 0.5806 with 4.502% outage | Infeasible under the specified cap |
| Same NeST condition | Fixed-slow LP DINO 0.5032 with 1% outage | Feasible stronger comparison |

Exact files:

- `A/var_comm_nomercy_audit_20261201/dir6b/dir6b_nomercy_summary.json`
- `A/var_comm_nomercy_audit_20261201/dir7a/dir7a_nomercy_summary.json`
- `A/var_comm_nomercy_audit_20261201/nest_realframe/nest_realframe_nomercy_summary.json`

The NeST summary reports 120,000 logical frames but only 50 calibration and 50 evaluation sources. Statistical independence must be assessed at source level.

---

# 2. Dataset and split forensics

## 2.1 Verified ImageNet lineage

### Actual arrays

I computed SHA-256 over individual contiguous uint8 CHW images from the following local arrays. These comparisons do not rely on split names or manuscript descriptions.

| Dataset | Exact file | Images | Recorded role |
|---|---|---:|---|
| Phase 0 training | `A/uap_mimo_jscc_phase0_20261207/data/train.npy` | 6,000 | Training |
| Phase 0 validation | `A/uap_mimo_jscc_phase0_20261207/data/val.npy` | 200 | Validation |
| Phase 0 test | `A/uap_mimo_jscc_phase0_20261207/data/test.npy` | 256 | Evaluation |
| Phase 1 training | `U/train_15k.npy` | **15,500** | Training |
| Phase 1 validation | `U/val_500.npy` | 500 | Development and calibration |
| Phase 1 Test500 | `U/test_500.npy` | 500 | Evaluation, subsequently reused |
| Ext400 | `M/inputs/original_u8.npy` | 400 | External evaluation, later calibration and selection |
| Calibration48 | `A/dir2_baseline_audit_20261205/inputs/calibration48.npz` | 48 | Swin support calibration |
| Selection32 | `A/dir2_baseline_audit_20261205/inputs/selection32.npz` | 32 | Selection |
| Clean300 | `B/outputs/routeB_swin_nq_uclr_runtime/assets/imagenet_clean300.npz` | 300 | Filtered evaluation bank |

All nine UAP, Ext400 and calibration arrays contain unique exact pixels within their own arrays. Their image dimensions are 3×256×256.

Supporting manifests:

- `A/uap_mimo_jscc_phase0_20261207/data/manifest.json`
- `U/manifest_phase1.json`
- `M/outputs/SemTrack_去重复验.json`
- `twc_sdoamp_jscc_20261210/semantic_metrics_twc.py`

The final file resolves Ext400 target labels from ImageNet synset IDs using timm's class mapping.

### Verified cross-bank intersections

| Bank A | Bank B | Shared images | Check |
|---|---|---:|---|
| Phase 0 train6000 | Phase 1 train15500 | 5,800 | Pixel SHA-256 |
| Phase 0 val200 | Phase 1 val500 | 100 | Pixel SHA-256 |
| Phase 0 test256 | Phase 1 Test500 | 156 | Pixel SHA-256 |
| Phase 1 train15500 | Test500 | 0 | Pixel SHA-256 |
| Phase 1 train15500 | val500 | 0 | Pixel SHA-256 |
| Phase 1 val500 | Test500 | 0 | Pixel SHA-256 |
| Ext400 | Phase 0 or Phase 1 train, validation and test | 0 | Pixel SHA-256 |
| Earlier Val256 | Ext400 | 100 | Pixel SHA-256 and source IDs |
| Earlier Val256 | Test500 | 156 | Pixel SHA-256 |
| Earlier Train1000 | Phase 1 train15500 | 1,000 | Pixel SHA-256 |
| Earlier Train1000 | Phase 0 train6000 | 300 | Pixel SHA-256 |
| Earlier Common500 | Phase 1 Test500 | 0 | Stored pixel hashes |
| Calibration48 | Test500 / Ext400 | 31 / 17 | Pixel SHA-256 |
| Selection32 | Test500 / Ext400 | 24 / 8 | Pixel SHA-256 |
| Calibration48 | Earlier Val256 | 48 | Stored pixel hashes |
| Selection32 | Earlier Val256 | 32 | Stored pixel hashes |

Additional exact evidence:

- `A/var_comm_pilotfree_reliability_20261201/result/train1000.json`
- `A/var_comm_pilotfree_reliability_20261201/result/val256.json`
- `A/var_comm_pilotfree_reliability_20261201/result/common500.json`

**Common500 and Test500 must retain separate registry identities.** They have equal sample counts and different checked pixel populations.

### Clean300 reconstruction

I reconstructed Route B's selection from Ext400, obtaining exactly the registered 300 indices, and independently compared the cached image tensors to the selected Ext400 pixels.

All 300 match.

| Clean300 positions | Ext400 source composition | Earlier Val256 overlap | Earlier Selection32 overlap |
|---|---|---:|---:|
| All 300 | Ext400 positions spanning 0–315 | 65 | 7 |
| Dev150 `[0:150]` | 97 from Ext400 first 100, 53 from next 100 | 32 | 2 |
| Test150 `[150:300]` | 40 from Ext400 second 100, 110 from final 200 | 33 | 5 |
| Overnight Test200 `[50:250]` | 47 / 93 / 60 across those three partitions | 46 | 5 |

Evidence:

- `B/experiments/routeB-swin-nq-uclr-20261221/scripts/run_routeB_clean_overhaul.py`, function `load_imagenet_clean300`.
- `B/results/routeB_swin_nq_uclr_20261221/imagenet_clean300_meta.json`.
- `B/outputs/routeB_swin_nq_uclr_runtime/assets/imagenet_clean300.npz`.
- `B/experiments/routeB-swin-nq-uclr-20261221/CODEX_ROUND2_AUDIT.md`.

**Interpretation:** Route B successfully removed the intended training, validation and calibration48 intersections. Its selection did not remove every earlier evaluation or development exposure.

## 2.2 Loader-specific split collisions

| Loader or project | Actual selection | Implication |
|---|---|---|
| `L/src/l1l2_core/datasets.py` | Clean300 dev `[0:150]`, test `[150:300]` | Shared across L1/L2 waves |
| `T/src/tier12_common/data.py` | Same Clean300 indices | Complete test150 reuse |
| `O/code/common_eval.py` | Cal50 `[0:50]`, Test200 `[50:250]` | Test200 overlaps lab dev150 by 100 and lab test150 by 100 |
| `O/code/run_pilot_c_second_pass.py` | First 150 of overnight Test200 | Actual Clean300 `[50:200]`, different from lab Test150 |
| `S/code/comsoc_shared_eval.py` | Ext calibration `[0:64]`, Ext100 `[100:200]` | Existing Ext400 bank |
| `S/code/pilot4_anytime_conformal_silent.py` | Ext400 Cal200/Test200 | Reuses other papers' evaluation bank for calibration |
| `S/code/pilot4_and_6_surgical_addendum.py` | CalA80, CalB120, Test200 | Improved within-protocol calibration separation |
| `E/paper1_jsac_5gnr_soft_hddcm/run_paper1_5gnr_ldpc_soft_hddcm.py` | Val500 first 16 for calibration, Ext400 first 100 for evaluation | Different Ext100 definition |
| `E/paper2_iclr_spatial_spectral_cond_rae/run_paper2_phase2_staircase_and_highdoppler.py` | Train15500 first 10,000, validation first 64, Ext400 `[200:400]` | Same evaluation images as anytime stopping Test200 |
| `E/paper2_iclr_spatial_spectral_cond_rae/run_paper2_deepen_gpu2_rdp_tdlc_complexity.py` | Train first 4,000, validation first 40 | Nested fitting and validation populations |

The two Ext100 definitions cover different images. Future experiment manifests should specify the parent dataset and index set.

### Historical calibration leakage

Two documented cases require explicit annotation.

1. **Swin-OMA-Flow Round 2:** 10/200 evaluation images participated in unlabeled support calibration. Its later revision reports zero such overlap.

   Evidence: `F/results/codex_round2_audit_report.md`, `F/results/codex_round3_audit_report.md`, `F/FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`.

2. **Route B original candidate bank:** 17/400 overlap calibration48. The filtered Clean300 repair is verified.

   Evidence: `B/experiments/routeB-swin-nq-uclr-20261221/CODEX_ROUND2_AUDIT.md`.

The earlier template remains relevant to other projects. I compared `A/dir2_baseline_audit_20261205/results/template.json` to `B/experiments/routeB-swin-nq-uclr-20261221/configs/swin_nested_template.json`. Their calibration IDs, nested order, per-rate tables, calibration size and torch settings are identical.

`S/code/pilot4_anytime_conformal_silent.py` imports the loader from `E/paper1_jsac_5gnr_soft_hddcm/run_paper1_deepen_gpu2_crossparadigm_multirate_tdlc.py`, which reads that template.

Among the 17 calibration images in Ext400, **seven fall inside `[200:400]`**, the later anytime test partition. Its support-selection lineage consequently has unlabeled calibration exposure even though its CalA/CalB index split is internally disjoint.

This is a confirmed calibration/test dependency. I found no evidence that supervised labels from those seven images were used to train the receiver.

## 2.3 COCO and OpenImages

### Local source inventory

| Exact path | Local count | Unit / annotations |
|---|---:|---|
| `P/coco2017/train2017/` | 118,287 | Image, captions, instances, person keypoints |
| `P/coco2017/val2017/` | 5,000 | Image, same annotation families |
| `P/openimages/pos/` | 48,000 | Image, selected positive pool |
| `P/openimages/neg/` | 20,000 | Image, selected negative pool |
| `P/crowdhuman/train/Images/` | 15,000 | Image, ODGT human annotations |
| `P/crowdhuman/val/Images/` | 4,370 | Image, ODGT human annotations |
| `P/widerface/WIDER_train/images/` | 12,880 | Image, face boxes |
| `P/widerface/WIDER_val/images/` | 3,226 | Image, face boxes |
| `P/ochuman/ochuman/images/` | 5,081 | Images with occlusion-related human annotations |
| `P/ochuman/ochuman/ochuman_coco_format_val_range_0.00_1.00.json` | 2,500 | Annotated image records |
| `P/ochuman/ochuman/ochuman_coco_format_test_range_0.00_1.00.json` | 2,231 | Annotated image records |
| `P/lvis/lvis_v1_train.json` | Count unverified | Instance annotation bank |
| `P/coco_wholebody/coco_wholebody_train_v1.0.json` | Count unverified | Whole-body annotations |
| `P/resized640_part1/` | 145,403 | Mixed-source image derivatives |
| `P/resized640_part2/` | 66,473 | Mixed-source image derivatives |

Annotation sources include `P/coco2017/annotations/`, `P/openimages/meta/`, `P/crowdhuman/annotation_train.odgt`, `P/crowdhuman/annotation_val.odgt` and `P/widerface/wider_face_split/`.

COCO train/validation have zero intersecting filename IDs. OpenImages positive/negative likewise have zero intersecting filename IDs. Neither comparison establishes perceptual uniqueness.

### Resized640 provenance — critical

I removed the dataset-specific filename prefixes and matched source IDs against the local original directories.

| Derivative | Prefix | Files | Exact source-ID matches |
|---|---|---:|---:|
| Part 1 | `coco__` | 63,625 | 63,625 COCO train |
| Part 1 | `bg__` | 54,172 | 54,172 COCO train |
| Part 1 | `crowd__` | 14,981 | 14,981 CrowdHuman train |
| Part 1 | `wider__` | 12,625 | Direct original filename mapping unresolved |
| Part 2 | `oid_pos__oid_` | 8,616 | 8,616 OpenImages positive |
| Part 2 | `portrait__oid_` | 39,384 | 39,384 OpenImages positive |
| Part 2 | `bg__oidneg_` | 18,473 | 18,473 OpenImages negative |

Exact evidence directories: `P/resized640_part1/`, `P/resized640_part2/` and the source directories in the preceding table.

**Disposition:** Quarantine both resized pools from external-confirmation claims. I did not establish that any particular semantic-communication training run used these derivatives. Their source overlap is established independently of that question.

### Actual COCO subsets

| Subset | Defined selection | Role and reuse |
|---|---|---|
| COCO train4000 | Sorted files, NumPy seed 42, `[0:4000]` | L1/L2 and Tier12 training |
| COCO train3500 | Shared loader first 3,500 | CopulaPilot receiver fitting |
| COCO fit240 | Seed 42, `[4000:4240]` | Track A/C calibration and fitting |
| COCO train800 | Seed 42, `[4240:5040]` | Track C training |
| COCO fit256 | Seed 42, `[4000:4256]` | Wave calibration; shares 16 positions with later train800 |
| COCO120 | Val seed 42 `[0:120]` | Repeated L1/L2 tests |
| COCO200 | Val seed 42 `[0:200]` | Tier12 diagnostic, evaluation and subsequent calibration |
| COCO200 alternative | Val seed 101 `[0:200]` | VecFlow |
| COCO hard100 | DINO-selected 50 pairs from seed 42 `[200:1200]` | MomentMAC stress testing |
| COCO150 blind R2B | Val seed 42 `[1000:1150]` | Codec phase reference generalization |
| COCO120 blind R3 | Val seed 42 `[1000:1120]` | Repeated phase-reference evaluation |
| Route B COCO200 | Sorted ID, caption available, minimum side 256 | Swin-NQ and OMA evaluation |
| Story COCO100 | Sorted ID, caption available, minimum side 420 | Communications papers |
| Story Cal60/Test120 | Sorted ID, ≥5 captions, minimum side 380 | Multimodal assistance and interoperability |
| Story vocabulary600 | Subsequent images, three captions each | Concept dictionary fitting |

Exact loader evidence:

- `L/src/l1l2_core/datasets.py`
- `L/src/l1l2_core/wave.py`
- `L/src/trackA_orthoroute/common.py`
- `L/src/trackB_matryoshka/datasets_ext.py`
- `L/src/trackC_adardp/datasets.py`
- `T/tracks/track1_vecflow/data_flow.py`
- `T/tracks/track2_momentmac/evaldata4k.py`
- `T/tracks/track3_copulapilot/report32.py`
- `T/tracks/track4_aliasbit/data.py`
- `T/papers/codec_phase_reference/common_protocol.py`
- `T/papers/codec_phase_reference/r3_pareto_and_blindtest/data.py`
- `B/experiments/routeB-swin-nq-uclr-20261221/src/swin_nq_routeB/formal_common.py`
- `S/code/comsoc_shared_eval.py`
- `S/code/pilot3_antibiotics_and_esperanto.py`

### Additional independently verified COCO intersections

| Comparison | Shared IDs or hashes |
|---|---:|
| Tier12 seed-42 COCO200 versus L1/L2 COCO120 | 120 |
| VecFlow seed-101 COCO200 versus seed-42 COCO200 | 9 |
| Story COCO100 versus seed-42 COCO120 | 3 |
| Story COCO100 versus seed-42 COCO200 | 8 |
| Story COCO100 versus Story multimodal Cal60 | 56 |
| Story COCO100 versus Story multimodal Test120 | 44 |
| Story COCO100 versus Route B COCO200 | 100 |
| Story multimodal Cal60+Test120 versus Route B COCO200 | 164 |
| MomentMAC hard100 versus R2B blind150 | 17 |
| MomentMAC hard100 versus R3 blind120 | 16 |
| R3 blind120 versus R2B evaluation | **120** |
| R3 combined 200 versus R2B train4000 | 0 |
| R3 combined 200 versus R2B dev150 | 0 |

The two cached COCO200 files in Route B and Swin-OMA have identical whole-file SHA-256 values.

Evidence:

- `B/outputs/routeB_swin_nq_uclr_runtime/cache/coco256_val200.pt`
- `F/cache/coco256_val200.pt`
- `T/tracks/track2_momentmac/cache/eval4k.pt`
- `T/results/phase_ref_r2b_generalization.json`
- `T/papers/codec_phase_reference/r3_pareto_and_blindtest/cache/sources.json`
- `T/papers/codec_phase_reference/r3_pareto_and_blindtest/preregistration.md`

The R3 overlap is particularly consequential because the hash comparison is against recorded evaluation pixels. Changing the experiment name or channel seed cannot restore source independence.

### OpenImages subsets

I reconstructed each loader's ordering and eligibility filters from the actual image headers.

| Subset | Selection | Images |
|---|---|---:|
| Track A | First 100 sorted filenames | 100 |
| Track B | Seed 42, minimum side 256 | 100 |
| Track C | Seed 20261227, RGB, minimum side 512 | 60 |
| Tier12 R3 | Seed 20261227, first successfully loaded 80 | 80 |

Track A, Track B and Track C have mutually disjoint filename sets under the current directory contents. Tier12's R3 selection contains **all 60 Track C images**.

Evidence: `L/src/trackA_orthoroute/common.py`, `L/src/trackB_matryoshka/datasets_ext.py`, `L/src/trackC_adardp/datasets.py`, `T/papers/codec_phase_reference/common_protocol.py`, `T/papers/codec_phase_reference/r3_pareto_and_blindtest/data.py`.

### Other locally available image collections

These were counted directly. Their use in semantic-communication experiments was not established.

| Directory beneath `P/r7_5_extra/` | Images | Evidence |
|---|---:|---|
| `asian_celeb/images_c640/` | 24,000 | `asian_celeb/manifest.jsonl` |
| `deepfashion_mm/images_c640/` | 36,000 | `deepfashion_mm/manifest.jsonl` |
| `shhq_fullbody/images_c640/` | 8,000 | `shhq_fullbody/manifest.jsonl` |
| `p3m_500_np/images_c640/` | 500 | `p3m_500_np/manifest.jsonl`, paired `alpha_c640/` |
| `lolita_dress_chin/images_c640/` | 993 | `lolita_dress_chin/manifest.jsonl` |
| `oid_v7_mirror/pos_c640/` | 1,200 | `oid_v7_mirror/manifest.jsonl` |
| `oid_v7_mirror/hardneg_c640/` | 95 | Same manifest |

The independent unit for person-centric datasets may need to be identity or scene. File count alone cannot establish it.

## 2.4 Historical VAR runtime datasets and caches

| Asset | Independent unit / local count | Role | Evidence |
|---|---|---|---|
| Historical1900 | 1,900 ILSVRC2012 validation JPEGs | Historical source bank | `R/assets/historical1900_v1/` |
| Historical337 | 337 ILSVRC2012 validation JPEGs | Historical official subset | `R/assets/historical337_official_v1/` |
| Fixed-existing sources | 32 + 68 + 900 NPZ sources | Historical full1000 source cache | `R/assets/fixed_existing32_seed_v1/`, `R/assets/fixed_existing68_seed_v1/`, `R/assets/fixed_existing900_seed_v1/` |
| Mismatch raw100 | 100 NPZ | Existing Common500 source cache | `R/assets/mismatch_raw100_seed_v1/VAR_COMM/outputs/MAIN-RAW64-20261007/common500_source_assets_v1/assets/` |
| Timing16 | 16 NPZ | Historical development timing subset | `R/assets/timing_fixed16_seed_v1/VAR_COMM/outputs/CONTENT-REAL-64QAM-20261006/H/development100_assets/sources/` |
| Common500 | 500 source-ID records | Historical formal holdout, later widely reused | `V/.research/main_raw64_20261007/take_over_v1/current/common500_source_assets_v1/manifest.json` |
| Original 20k/1k | Reported RGB/latent caches | Training and calibration | `V/RESEARCH_STATUS.md` |
| NeST unified | 50 calibration, 50 evaluation in no-mercy comparison | Reliability/feedback investigation | `A/var_comm_nomercy_audit_20261201/nest_realframe/nest_realframe_nomercy_summary.json` |
| CIFAR-10 FAST | 8,192 fitting, 512 validation, first 2,048 test | Original-link verification and rotation fitting | `A/dir2_fast_official_20261204/REPORT_zh.md` |
| Kodak24 | 24 full-resolution images | Historical and repeated evaluation | `A/dir2_baseline_audit_20261205/inputs/kodim01.png` through `kodim24.png` |

I compared normalized ILSVRC image IDs for Historical1900, Historical337, Common500 and Ext400. These four registered collections were pairwise disjoint in that check.

This does not establish that Historical1900 or Historical337 are unused. Both are explicitly historical assets.

All 24 Kodak files matched the UAP Phase 1 manifest hashes. All 24 local Route B Kodak assets matched those same hashes. Full-image, 512 crop and 256 crop performance therefore represent correlated evaluations of the same original sources.

## 2.5 Video, temporal queries and measured channels

| Dataset / subset | Units | Role | Evidence |
|---|---:|---|---|
| DAVIS fit | 40 sequences | Training/fitting | `A/dir2_causal_video_binning_20261207/data/davis.json` |
| DAVIS calibration | 20 sequences | Calibration | Same file |
| DAVIS validation/test | 30 sequences | Repeated evaluation | Same file |
| DAVIS test-dev | 30 sequences | External evaluation | `A/dir2_causal_video_binning_20261207/data/davisdev.json` |
| Xiph CIF | 26 sequences | External evaluation | `A/dir2_causal_video_binning_20261207/data/xiph.json` |
| HD720 | 8 sequences | HD confirmation, 48-frame sequences | `A/dir2_causal_video_binning_20261207/hd_confirmation_zh.md` |
| Dual-codec standard suite | 86 sequences | Repeated test across codec revisions | `dualcodec_mimo_semvideo_v6_qobmc_jsac_20261215/REPORT_PLAIN_zh.md` |
| S² R1 | 35 fitting, 10 calibration, 20 DAVIS test, 10 Xiph120, 12 HD720 | Training, calibration and evaluation | `s2_plh_r1_flagship_20261216/arena_r1/data/checksums.json` |
| ImageNetV2 temporal pairs | Two batches, each 200 calibration and 800 test current images | Semantic history and prior override | `A/prior_override_20261225/report.md` |
| Breakfast | 52 people, 433 videos, 31/8/13 person split | Training, calibration and causal testing | `A/receiver_memory/20261225_causal/report.md` |
| 50Salads | 25 people, five folds of 15/5/5 | Offline external validation | `A/receiver_memory/20261225_external/report.md` |
| UCI HAPT | 30 people, 16/5/9 | Temporal activity queries | Same file |
| MHEALTH | 10 people | Repeated wearable studies | `A/receiver_memory/20261227_result97/paper.md` |
| PAMAP2 | 9 people | Cross-domain wearable studies | Same file |
| DSADS | 8 people inferred from 27 total across three sources | Transfer investigation | `A/receiver_memory/STATE.md` |
| Bonn / Vienna measured MIMO | Number of independent trajectories unverified | Measured-channel stress tests | `camp_jscc_channel_adapt_20261214/REPORT_zh.md` |

For DAVIS, DAVIS-dev and Xiph I verified 90, 30 and 26 cached NPZ files respectively, with 14 frames per sequence.

The S² R1 checksum names match ten earlier DAVIS test names, ten DAVIS-dev names and ten Xiph names. This is sequence-name reuse evidence. It does not establish that the temporal crops are identical.

`S/code/pilot6_one_bit_regret_davis.py` evaluates 90 target frames from 30 video sequences with a DINO-based foreground prototype. The independent unit is the sequence. The pilot uses proxy semantic masks, so a claim of native ground-truth segmentation accuracy would require additional evidence.

## 2.6 Contamination classification

| Category | Verdict |
|---|---|
| **A. Sample reuse** | Confirmed extensively across Clean300, Ext400, Kodak, COCO, OpenImages, DAVIS, Xiph and historical validation banks. |
| **B. Iterative tuning on results** | Confirmed. Examples include the explicit outcome-triggered in-band follow-up, Wave 2 exploratory endpoint retry, Tier12 mechanism selection and repeated video revisions. |
| **C. True train/test leakage** | No exact pixel duplication detected in the inspected UAP train/test arrays. Documented calibration-to-test exposure exists in earlier Swin experiments and reused template lineage. Supervised test-label training was not established. |
| **D. Unverified provenance** | Near-duplicate crops, GQA/Visual Genome connections, broader foundation-model training overlap, historical external assets and some transferred COCO derivatives remain unresolved. |

A useful example of documented iterative reuse is `A/var_comm_inband_image_frontiers_20261128/README_zh.md`, which explicitly states that its follow-up was triggered by the first findings and reused the same images, channels and noise.

## 2.7 Clean candidate pools and evidence gaps

**No inspected semantic-communication evaluation split qualifies as globally certified unused confirmation data.**

| Potential resource | Status |
|---|---|
| Remaining COCO images outside registered subsets | Candidate pool, requires complete historical ID subtraction and group deduplication |
| OpenImages negative pool | Candidate for task-specific controls, 18,473 IDs already present in resized derivatives |
| CrowdHuman validation and WIDER validation | Candidate restricted-domain stress sets, historical use and subject overlap unresolved |
| OCHuman annotated validation/test | Candidate occlusion benchmark, requires cross-dataset ID and image checks |
| P3M, fashion and person-centric extras | Candidate specificity tests, identity and licensing checks outstanding |
| Historical337/1900 | Exclude from “new data” claims |
| Kodak24 | Regression benchmark only |
| Clean300 and Ext400 | Development and historical comparisons only |
| DAVIS30/test-dev30/Xiph26 | Development and historical video comparisons only |

**Task-coverage gaps**

- **OCR and documents:** No dedicated, verified OCR, document-layout or text-recognition confirmation bank was established.
- **Counting and relations:** COCO instances support derived counting tasks. No audited GQA-style relational question bank was established.
- **Audio and speech:** No verified speech communication or audio-transmission benchmark was established.
- **Video:** Multiple real sequence banks exist, but repeated use substantially limits independent confirmation.
- **Interactive tasks:** Receiver-memory projects already investigate temporal queries and adaptation. A separately registered closed-loop interactive benchmark remains unverified.
- **Measured channels:** Existing Bonn/Vienna results do not establish independent site, route or session holdouts for new experiments.

## 2.8 CSV dataset registry

The following CSV is suitable for importing into the lead's registry. Paths are relative to the workspace root. `HIST` denotes pre-Round-1 evidence. Problem IDs are audit identifiers. `unknown` preserves unresolved provenance. Licenses were not independently cleared.

```csv
dataset_id,source_name,official_url_or_local_path,version_or_hash,independent_unit,total_units,split_name,usage_role,branch_or_project,round_id,problem_id,influenced_design_or_selection,pretrain_or_eval_overlap_note,id_intersection_checked,independence_status,license_and_notes
IN-P0-TR,ImageNet,analysis/uap_mimo_jscc_phase0_20261207/data/train.npy,phase0,image,6000,train,train,UAP,HIST,MIMO,yes,5800 shared with phase1 training,yes,training_only,unverified
IN-P0-VA,ImageNet,analysis/uap_mimo_jscc_phase0_20261207/data/val.npy,phase0,image,200,val,dev,UAP,HIST,MIMO,yes,100 shared with phase1 validation,yes,development,unverified
IN-P0-TE,ImageNet,analysis/uap_mimo_jscc_phase0_20261207/data/test.npy,phase0,image,256,test,explore,UAP,HIST,MIMO,unknown,156 shared with Test500,yes,reused,unverified
IN-P1-TR,ImageNet,analysis/uap_mimo_jscc_phase1_twc_20261207/data/train_15k.npy,phase1,image,15500,train,train,UAP-CAMP-RAE,HIST,MIMO,yes,zero exact Train-Test500 overlap,yes,training_only,unverified
IN-P1-VA,ImageNet,analysis/uap_mimo_jscc_phase1_twc_20261207/data/val_500.npy,phase1,image,500,val,cal_dev,UAP-RAE-DDCM,HIST,CAL,yes,Cal16 Val40 Val64 are nested,yes,development,unverified
IN-P1-TE,ImageNet,analysis/uap_mimo_jscc_phase1_twc_20261207/data/test_500.npy,phase1,image,500,test,explore_stress,UAP-CAMP-HARQ,HIST,MIMO,yes,31 Cal48 and 24 Selection32 matches,yes,reused,unverified
IN-EXT400,ImageNet,analysis/semtrack_mimo_jscc_20261208/review_v32_20261208/inputs/original_u8.npy,20261208,image,400,external,explore_cal,SemTrack-CAMP-RAE-DDCM,HIST,SEM,yes,17 Cal48 and 8 Selection32 matches,yes,reused,unverified
IN-EXT100-A,ImageNet,analysis/semtrack_mimo_jscc_20261208/review_v32_20261208/inputs/original_u8.npy,Ext400,image,100,0:100,explore,Soft-DDCM,HIST,GEN,yes,shared with anytime calibration,yes,reused,unverified
IN-EXT100-B,ImageNet,analysis/semtrack_mimo_jscc_20261208/review_v32_20261208/inputs/original_u8.npy,Ext400,image,100,100:200,explore,Story-ComSoc,HIST,PHY,yes,shared with anytime calibration,yes,reused,unverified
IN-EXT200,ImageNet,analysis/semtrack_mimo_jscc_20261208/review_v32_20261208/inputs/original_u8.npy,Ext400,image,200,200:400,explore,RAE-Anytime,HIST,GEN,yes,7 inherited support calibration matches,yes,reused,unverified
IN-CAL48,ImageNet,analysis/dir2_baseline_audit_20261205/inputs/calibration48.npz,20261205,image,48,calibration,cal,SwinTemplate,HIST,SUPPORT,yes,17 Ext400 and 31 Test500,yes,calibration_only,unverified
IN-SEL32,ImageNet,analysis/dir2_baseline_audit_20261205/inputs/selection32.npz,20261205,image,32,selection,dev,Direction2,HIST,SUPPORT,yes,8 Ext400 and 24 Test500,yes,development,unverified
IN-CLEAN300,ImageNet,code/VAR_COMM.routeB-swin-nq/outputs/routeB_swin_nq_uclr_runtime/assets/imagenet_clean300.npz,20261221,image,300,clean300,explore,RouteB,HIST,JSCC,yes,all 300 from Ext400 and 65 earlier Val256,yes,reused,unverified
IN-CLEAN-DEV150,ImageNet,code/VAR_COMM.routeB-swin-nq/outputs/routeB_swin_nq_uclr_runtime/assets/imagenet_clean300.npz,20261221,image,150,0:150,dev_cal,Tier12-L1L2,HIST,JSCC,yes,100 overlap overnight Test200,yes,development,unverified
IN-CLEAN-TEST150,ImageNet,code/VAR_COMM.routeB-swin-nq/outputs/routeB_swin_nq_uclr_runtime/assets/imagenet_clean300.npz,20261221,image,150,150:300,explore,Tier12-L1L2,HIST,JSCC,yes,33 earlier Val256 and 5 Selection32,yes,reused,unverified
IN-OV-CAL50,ImageNet,l1_l2_img_video_overnight_20261226/code/common_eval.py,Clean300,image,50,0:50,cal,Overnight,HIST,GEN,yes,subset of lab dev150,yes,calibration_only,loader_reference
IN-OV-TEST200,ImageNet,l1_l2_img_video_overnight_20261226/code/common_eval.py,Clean300,image,200,50:250,explore,Overnight,HIST,GEN,yes,100 lab dev and 100 lab test,yes,reused,loader_reference
IN-COMMON500,ImageNet,code/VAR_COMM/.research/main_raw64_20261007/take_over_v1/current/common500_source_assets_v1/manifest.json,20261007,image,500,common500,explore_stress,VAR-Directions,HIST,VAR,yes,distinct from UAP Test500,yes,reused,unverified
IN-H1900,ImageNet,var_comm_runtime_20261010/assets/historical1900_v1,historical,image,1900,historical,explore,VAR,HIST,VAR,unknown,disjoint IDs from Common500 and Ext400,yes,historical,unverified
IN-H337,ImageNet,var_comm_runtime_20261010/assets/historical337_official_v1,historical,image,337,historical,explore,VAR,HIST,VAR,unknown,disjoint IDs from H1900 Common500 Ext400,yes,historical,unverified
IN-PILOT-TR1000,ImageNet,analysis/var_comm_pilotfree_reliability_20261201/result/train1000.json,20261201,image,1000,train1000,train,PilotFree,HIST,RX,yes,all within phase1 training,yes,training_only,manifest
IN-PILOT-VAL256,ImageNet,analysis/var_comm_pilotfree_reliability_20261201/result/val256.json,20261201,image,256,val256,dev,PilotFree,HIST,RX,yes,100 Ext400 and 156 Test500,yes,reused,manifest
KODAK24,Kodak,analysis/dir2_baseline_audit_20261205/inputs,24_png,image,24,full_crop,explore_stress,Multiple,HIST,IMAGE,yes,identical hashes across UAP and RouteB,yes,reused,unverified
COCO-TR,COCO2017,public_vision_datasets/coco2017/train2017,2017,image,118287,train,train,Multiple,HIST,IMAGE,yes,117797 shared resized IDs,yes,training_pool,unverified
COCO-TR4K,COCO2017,public_vision_datasets/coco2017/train2017,seed42,image,4000,0:4000,train,Tier12-L1L2,HIST,IMAGE,yes,multiple training runs,yes,training_only,unverified
COCO-FIT240,COCO2017,public_vision_datasets/coco2017/train2017,seed42,image,240,4000:4240,cal,TrackA-TrackC,HIST,IMAGE,yes,nested in Wave fit256,yes,calibration_only,unverified
COCO-TR800,COCO2017,public_vision_datasets/coco2017/train2017,seed42,image,800,4240:5040,train,TrackC,HIST,IMAGE,yes,16 shared with Wave fit256,yes,training_only,unverified
COCO-VAL,COCO2017,public_vision_datasets/coco2017/val2017,2017,image,5000,val,explore,Multiple,HIST,IMAGE,yes,zero train filename overlap,yes,partially_used,unverified
COCO-120,COCO2017,public_vision_datasets/coco2017/val2017,seed42,image,120,0:120,explore,L1L2,HIST,IMAGE,yes,nested in Tier12 COCO200,yes,reused,unverified
COCO-200,COCO2017,public_vision_datasets/coco2017/val2017,seed42,image,200,0:200,explore_cal,Tier12,HIST,IMAGE,yes,diagnostic and R3 calibration,yes,reused,unverified
COCO-200-VEC,COCO2017,public_vision_datasets/coco2017/val2017,seed101,image,200,0:200,explore,VecFlow,HIST,IMAGE,yes,9 shared seed42 COCO200,yes,reused,unverified
COCO-HARD100,COCO2017,code/var-comm-tier12-lab/tracks/track2_momentmac/cache/eval4k.pt,seed42,pair,50,hard_pairs,stress_test,MomentMAC,HIST,MAC,yes,16 images shared with R3,yes,reused,DINO_selected
COCO-R2B150,COCO2017,code/var-comm-tier12-lab/results/phase_ref_r2b_generalization.json,seed42,image,150,1000:1150,explore,CodecPilot,HIST,PHASE,yes,120 identical R3 hashes,yes,reused,recorded_hashes
COCO-R3-120,COCO2017,code/var-comm-tier12-lab/papers/codec_phase_reference/r3_pareto_and_blindtest/cache/sources.json,seed42,image,120,1000:1120,explore,CodecPilot,HIST,PHASE,unknown,all 120 match R2B test,yes,reused,not_independent_confirmation
COCO-ROUTE200,COCO2017,code/VAR_COMM.routeB-swin-nq/outputs/routeB_swin_nq_uclr_runtime/cache/coco256_val200.pt,600520b9156afd5efddb,image,200,sorted_min256,explore,RouteB-OMA,HIST,IMAGE,yes,identical cache across two projects,yes,reused,hash_prefix
COCO-STORY100,COCO2017,l1_l2_story_ideas_verify_20261226/code/comsoc_shared_eval.py,sorted_min420,image,100,caption100,explore,Story-ComSoc,HIST,MULTIMODAL,yes,all within RouteB COCO200,yes,reused,loader_reference
COCO-STORY60,COCO2017,l1_l2_story_ideas_verify_20261226/code/pilot3_antibiotics_and_esperanto.py,sorted_min380,image,60,0:60,cal,Story,HIST,MULTIMODAL,yes,56 shared with caption100,yes,calibration_only,loader_reference
COCO-STORY120,COCO2017,l1_l2_story_ideas_verify_20261226/code/pilot3_antibiotics_and_esperanto.py,sorted_min380,image,120,60:180,explore,Story,HIST,MULTIMODAL,yes,44 shared with caption100,yes,reused,loader_reference
OI-POS,OpenImages,public_vision_datasets/openimages/pos,local,image,48000,pos,explore,Multiple,HIST,IMAGE,yes,all shared with resized640 part2,yes,partially_used,unverified
OI-NEG,OpenImages,public_vision_datasets/openimages/neg,local,image,20000,neg,unknown,Unknown,HIST,IMAGE,unknown,18473 shared with resized640 part2,yes,unverified,unverified
OI-A100,OpenImages,public_vision_datasets/openimages/pos,sorted,image,100,first100,stress_test,TrackA,HIST,IMAGE,yes,disjoint from B100 C60,yes,exposed,unverified
OI-B100,OpenImages,public_vision_datasets/openimages/pos,seed42,image,100,min256,stress_test,TrackB,HIST,IMAGE,yes,disjoint from A100 C60,yes,exposed,unverified
OI-C60,OpenImages,public_vision_datasets/openimages/pos,seed20261227,image,60,min512_RGB,stress_test,TrackC,HIST,IMAGE,yes,all within R3 OpenImages80,yes,reused,unverified
OI-R3-80,OpenImages,public_vision_datasets/openimages/pos,seed20261227,image,80,first80,explore,CodecPilot,HIST,PHASE,unknown,60 TrackC matches,yes,reused,loader_reconstructed
RESIZE1,Mixed,public_vision_datasets/resized640_part1,local,image,145403,part1,unknown,Unknown,HIST,IMAGE,unknown,COCO CrowdHuman and unresolved WIDER derivatives,partial,quarantine,unverified
RESIZE2,Mixed,public_vision_datasets/resized640_part2,local,image,66473,part2,unknown,Unknown,HIST,IMAGE,unknown,OpenImages positive and negative derivatives,yes,quarantine,unverified
CROWD-TR,CrowdHuman,public_vision_datasets/crowdhuman/train/Images,local,image,15000,train,unknown,Unknown,HIST,DETECTION,unknown,14981 resized matches,yes,unverified,unverified
CROWD-VA,CrowdHuman,public_vision_datasets/crowdhuman/val/Images,local,image,4370,val,unknown,Unknown,HIST,DETECTION,unknown,unknown,no,candidate,unverified
WIDER-TR,WIDERFACE,public_vision_datasets/widerface/WIDER_train/images,local,image,12880,train,unknown,Unknown,HIST,DETECTION,unknown,derivative mapping unresolved,partial,unverified,unverified
WIDER-VA,WIDERFACE,public_vision_datasets/widerface/WIDER_val/images,local,image,3226,val,unknown,Unknown,HIST,DETECTION,unknown,unknown,no,candidate,unverified
OCHUMAN,OCHuman,public_vision_datasets/ochuman/ochuman/images,local,image,5081,all,unknown,Unknown,HIST,DETECTION,unknown,annotation coverage incomplete,no,candidate,unverified
DAVIS-FIT,DAVIS,analysis/dir2_causal_video_binning_20261207/data/davis.json,14frames,sequence,40,fit,train,VideoSuite,HIST,VIDEO,yes,reused across video revisions,yes,training_only,unverified
DAVIS-CAL,DAVIS,analysis/dir2_causal_video_binning_20261207/data/davis.json,14frames,sequence,20,cal,cal,VideoSuite,HIST,VIDEO,yes,reused calibration,yes,calibration_only,unverified
DAVIS-TEST,DAVIS,analysis/dir2_causal_video_binning_20261207/data/davis.json,14frames,sequence,30,test,explore,VideoSuite-Story,HIST,VIDEO,yes,repeated video evaluation,yes,reused,unverified
DAVIS-DEV,DAVIS,analysis/dir2_causal_video_binning_20261207/data/davisdev.json,14frames,sequence,30,external,stress_test,VideoSuite,HIST,VIDEO,yes,used in dualcodec suite,yes,reused,unverified
XIPH26,Xiph,analysis/dir2_causal_video_binning_20261207/data/xiph.json,14frames,sequence,26,external,stress_test,VideoSuite,HIST,VIDEO,yes,10 name matches S2 Xiph120,yes,reused,unverified
HD720-8,XiphHD,analysis/dir2_causal_video_binning_20261207/data/hd720,48frames,sequence,8,external,stress_test,VideoSuite,HIST,VIDEO,yes,source reuse across later revisions,partial,reused,unverified
BREAKFAST,Breakfast,analysis/receiver_memory/20261225_causal/report.md,20261225,participant,52,31_8_13,train_cal_explore,ReceiverMemory,HIST,TEMPORAL,yes,multiple rounds share participants,partial,reused,report_reference
SALADS50,50Salads,analysis/receiver_memory/20261225_external/report.md,20261225,participant,25,5fold,train_cal_explore,ReceiverMemory,HIST,TEMPORAL,yes,upstream temporal causality unverified,partial,reused,offline_only
HAPT,UCI-HAPT,analysis/receiver_memory/20261225_external/report.md,20261225,participant,30,16_5_9,train_cal_explore,ReceiverMemory,HIST,TEMPORAL,yes,shared historical activity task,partial,reused,report_reference
MHEALTH,UCI-MHEALTH,analysis/receiver_memory/20261227_result97/paper.md,20261227,participant,10,study,explore,ReceiverMemory,HIST,TEMPORAL,yes,prior investigations,no,reused,report_reference
PAMAP2,UCI-PAMAP2,analysis/receiver_memory/20261227_result97/paper.md,20261227,participant,9,study,stress_test,ReceiverMemory,HIST,TEMPORAL,yes,cross-domain transfer,no,exposed,report_reference
```

---

# 3. Local pretrained models, checkpoints and reusable components

## 3.1 Physically present major pretrained weights

Sizes below are filesystem sizes in bytes. Presence does not certify successful loading or correct inference.

| Model / component | Exact local path | Bytes |
|---|---|---:|
| VGGT-1B | `E/checkpoints/vggt_1b/model.safetensors` | 5,026,367,224 |
| SD1.5 UNet | `E/checkpoints/sd15_fp16/unet/diffusion_pytorch_model.safetensors` | 3,438,167,540 |
| CovAlign RAE DiT-B 400k | `E/checkpoints/covalign_rae/checkpoints/main_400k_fp32/dit_b_dinov2_covalign_fp32_400k.pt` | 2,104,320,204 |
| SD1.5 text encoder | `E/checkpoints/sd15_fp16/text_encoder/model.safetensors` | 492,265,874 |
| DINOv2 wReg base | `E/checkpoints/dinov2_wreg_base/model.safetensors` | 346,358,296 |
| RAE DINOv2 decoder | `E/checkpoints/rae_collections/decoders/dinov2/wReg_base/decB_ganv3/dinov2_decoder.pt` | 345,819,382 |
| SD1.5 VAE | `E/checkpoints/sd15_fp16/vae/diffusion_pytorch_model.safetensors` | 334,643,276 |
| VGG16 | `A/semtrack_mimo_jscc_20261208/runtime/torch/hub/checkpoints/vgg16-397923af.pth` | 553,433,881 |
| AlexNet | `A/semtrack_mimo_jscc_20261208/runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth` | 244,408,911 |
| Official SwinJSCC SA&RA | `A/dir2_baseline_audit_20261205/weights/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model` | 145,490,858 |
| SwinJSCC copy | `B/outputs/routeB_swin_nq_uclr_runtime/assets/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model` | 145,490,858 |
| Video CVST | `A/dir2_causal_video_binning_20261207/models/cvst_0.015.pth` | 102,364,192 |
| Image MIMO VLC | `A/dir2_causal_video_binning_20261207/models/base_img_mimo_vlc.pth` | 53,825,394 |
| RAFT-small | `A/dir2_delivery_beyond_prefix_20261207/models/raft_small_C_T_V2-01064c6d.pth` | 4,006,189 |

SwinJSCC acquisition provenance is preserved in `A/dir2_baseline_audit_20261205/weights/provenance.json`, including SHA-256 `eaa56bc7ba82c2d145afced4b54f563253e7e9c59dba2f868076ee8a0066887c`.

## 3.2 Locally trained checkpoints

Counts and aggregate bytes refer to checkpoint files directly inside the listed directories.

| Directory / file | Files | Aggregate bytes |
|---|---:|---:|
| `F/checkpoints/` | 80 | 7,334,684,429 |
| `B/outputs/routeB_swin_nq_uclr_runtime/trackB_tccn_rev/ckpts/` | 17 | 2,293,836,562 |
| `B/outputs/routeB_swin_nq_uclr_runtime/trackB_clean_v3/ckpts/` | 9 | 1,288,217,190 |
| `B/outputs/routeB_swin_nq_uclr_runtime/trackB_formal/ckpts/` | 1 | 60,128,903 |
| `A/dir2_multibaseline_20261205/models/` | 26 | 2,354,945,202 |
| `A/dir2_spatial_quality_20261205/models/` | 17 | 1,870,169,989 |
| `A/dir2_sara_improvement_20261205/models/` | 17 | 1,293,417,127 |
| `A/uap_mimo_jscc_phase0_20261207/models/` | 24 | 664,761,314 |
| `A/uap_mimo_jscc_phase1_twc_20261207/models/` | 30 | 772,901,586 |
| `camp_jscc_channel_adapt_20261214/results/models/` | 15 | 572,403,786 |
| `s2_plh_r2_flagship_20261216/codec_r2/checkpoints/` | 4 | 216,151,066 |
| `L/results/checkpoints/` | 11 | 10,270,263 |
| `code/var-comm-trackB-matryoshka/results/checkpoints/` | 45 | 56,504,451 |
| `code/var-comm-trackC-adardp/results/checkpoints/` | 33 | 6,647,901 |
| `T/tracks/track2_momentmac/checkpoints/` | 5 | 62,777,007 |
| `T/tracks/track3_copulapilot/checkpoints/k32/receivers.pt` | 1 | 2,610,568 |
| `T/tracks/track1_vecflow/ScalarFlow.pt` | 1 | 15,141,301 |
| `T/tracks/track1_vecflow/VecFlow.pt` | 1 | 15,140,581 |
| `code/VAR_COMM.kronecker-rae-bridge/checkpoints/rectangular_anisobridge_train4k.pt` | 1 | 19,045,663 |
| `code/VAR_COMM.kronecker-rae-bridge/checkpoints/isotropic_cond_flow_lora16.pt` | 1 | 19,041,803 |
| `code/VAR_COMM.kronecker-rae-bridge/checkpoints/staircase_anisobridge_train10k.pt` | 1 | 19,047,245 |

## 3.3 Historical weights referenced but not locally verified

`R/assets/model_seed_v1/manifest.json` registers the following assets.

| Registered weight | Manifest bytes | Current status |
|---|---:|---|
| `vae_ch160v4096z32.pth` | 436,075,834 | Manifest-only in inspected seed directory |
| `var_d16.pth` | 1,243,116,346 | Manifest-only in inspected seed directory |
| `update_0038000_1789635001035591298.pt` | 776,381,628 | Historical Stage A registration |

The newer loaders in `T/src/tier12_common/paths.py` and `O/code/common_eval.py` reference the separate checkpoint namespace outside the authorized audit root. I did not inspect that namespace.

Likewise, `R/assets/clip_i_frozen_v1/weights/` was empty during this inspection. Existing references to CLIP, ConvNeXt and pilot metric weights do not establish their current presence beneath this root.

## 3.4 Cache hazards

Several large `.pt` files are precomputed inputs, endpoint tensors or decoded results. They should be explicitly registered as data-bearing artifacts.

| Cache | Bytes | Risk |
|---|---:|---|
| `code/var-comm-trackC-adardp/results/cache/trackC_train1_endpoints.pt` | 957,647,445 | Previously generated training endpoints |
| `code/var-comm-trackC-adardp/results/cache/trackC_coco_fit240_ofdm_inhomog_endpoints.pt` | 767,399,283 | Calibration endpoint reuse |
| `code/var-comm-trackC-adardp/results/cache/trackC_coco_train800_source.pt` | 642,254,629 | Source data embedded |
| `T/tracks/track3_copulapilot/cache/k32/train.pt` | 573,513,381 | Fixed training cache |
| `T/tracks/track2_momentmac/cache/eval4k.pt` | 382,005,208 | Fixed evaluation source IDs and paired features |
| `T/papers/codec_phase_reference/r3_pareto_and_blindtest/cache/encoded.pt` | 183,507,145 | Repeated evaluation images |
| `T/tracks/track1_vecflow/encoded.pt` | 145,198,097 | Fixed encoded data |
| `B/outputs/routeB_swin_nq_uclr_runtime/cache/coco256_val200.pt` | 55,569,047 | Reused COCO evaluation |

Route B also has 1,572 BPG cache tensors and 524 LDPC cache tensors under `B/outputs/routeB_swin_nq_uclr_runtime/trackB_tccn_rev/ckpts/`. These are cached comparison artifacts.

### Pretraining overlap assessment

| Backbone | Overlap assessment | Local evidence |
|---|---|---|
| VAR-d16 and associated VQVAE | ImageNet-family overlap risk. Exact pretraining membership unverified. | `R/assets/model_seed_v1/manifest.json`, `O/code/common_eval.py` |
| CovAlign RAE | ImageNet training/evaluation lineage explicitly present in upstream project documentation | `E/repos/covalign_rae/README.md` |
| NYU RAE | ImageNet-1K usage documented | `E/repos/nyu_rae/README.md` |
| Official SwinJSCC | Local protocol identifies DIV2K pretrained model | `T/results/track3_copulapilot.json` |
| SD1.5 | Web-scale and possible LAION overlap should remain unresolved pending original model-card verification | `E/checkpoints/sd15_fp16/` |
| DINOv2, CLIP, VGGT | Foundation-model source overlap with evaluation images unverified | `E/checkpoints/dinov2_wreg_base/`, `E/checkpoints/vggt_1b/`, `S/code/comsoc_shared_eval.py` |
| ConvNeXt, AlexNet, VGG | ImageNet-domain evaluator familiarity requires disclosure | `twc_sdoamp_jscc_20261210/semantic_metrics_twc.py`, `code/VAR_COMM.nr-soft-ddcm/README.md` |
| Project-trained adapters | Direct training-set reuse must follow the corresponding loader and checkpoint lineage | `L/src/trackC_adardp/datasets.py`, `E/paper2_iclr_spatial_spectral_cond_rae/run_paper2_phase2_staircase_and_highdoppler.py` |

I did not independently verify exact LAION, COCO or OpenImages pretraining membership for the foundation models. Such overlap should remain `unknown`, including when benchmark training/test IDs are internally disjoint.

---

# 4. Python environments and available packages

The two virtual environments use `.pth` files that redirect to the frozen package namespace. Inspecting only their immediate `site-packages` directories produces an incorrect empty-environment conclusion.

Exact evidence:

- `R/envs/frozen_visual_py310/pyvenv.cfg`
- `R/envs/frozen_ldpc_py311/pyvenv.cfg`
- `R/envs/frozen_visual_py310/lib/python3.10/site-packages/frozen_package_roots.pth`
- `R/envs/frozen_ldpc_py311/lib/python3.11/site-packages/frozen_package_roots.pth`

Their principal package metadata locations are:

- `R/assets/frozen_namespace_v1/external/home/USER/.local/lib/python3.10/site-packages/`
- `R/assets/frozen_namespace_v1/VAR_COMM/outputs/PRIOR-AWARE-UEP-20261004-V1/ldpc_environment/lib/python3.11/site-packages/`

| Package | frozen_visual_py310 | frozen_ldpc_py311 |
|---|---|---|
| Python | 3.10.12 | 3.11.15 |
| torch | 2.11.0+cu128 | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 | Not found |
| torchaudio | Not found | Not found |
| numpy | 2.2.6 | 2.2.6 |
| scipy | 1.15.3 | 1.15.3 |
| Pillow | 12.2.0 | 12.3.0 |
| matplotlib | 3.10.9 | 3.10.8 |
| diffusers | 0.38.0 | Not found |
| transformers | 5.12.1 | Not found |
| timm | 1.0.27 | Not found |
| lpips | 0.1.4 | Not found |
| open_clip_torch | 3.3.0 | Not found |
| scikit-learn | 1.7.2 | Not found |
| scikit-image | 0.25.2 | Not found |
| torchmetrics | 1.9.0 | Not found |
| torch-fidelity | 0.4.0 | Not found |
| accelerate | 1.14.0 | Not found |
| huggingface_hub | 1.21.0 | Not found |
| sionna-no-rt | Not found | 2.2.0 |
| pycocotools | Not found | Not found |
| datasets | Not found | Not found |
| easyocr | Not found | Not found |
| pytesseract | Not found | Not found |
| av / PyAV | Not found | Not found |
| decord | Not found | Not found |
| OpenCV / cv2 | Not found | Not found |

These are filesystem-package checks. I also successfully used the frozen visual environment's NumPy and Pillow for CPU-side image and array checks. I did not test CUDA execution or initialize the full model stack.

Project-specific vendoring exists, notably `E/runtime/pydeps/` and `A/dir2_multibaseline_20261205/runtime/`. Their availability should be recorded separately from the frozen environments.

**Practical implication:** Existing image experiments have a substantial reusable stack. Dedicated OCR, conventional video decoding, audio and dataset-library workflows require additional dependency qualification. The LDPC environment should remain separately identified in any cross-environment reproducibility manifest.

---

# 5. Top five concrete data and research risks

## P0 — 1. Repeated holdouts are driving method selection

**Evidence:** Clean300 is entirely contained in Ext400. Tier12 R3 reuses all 120 COCO test images from R2B. Track C and R3 share 60 OpenImages images.

**Required action:** Move all historically evaluated sources into a shared exposure registry. Reserve a source-disjoint confirmation population before Round 1 experimentation.

At minimum, subtract the IDs in `M/outputs/SemTrack_去重复验.json`, `T/results/phase_ref_r2b_generalization.json`, `T/papers/codec_phase_reference/r3_pareto_and_blindtest/cache/sources.json` and the registered historical source manifests.

## P0 — 2. Loader and cache lock-in silently reintroduce calibration information

**Evidence:** The frozen Swin template has 17 Ext400 matches. Seven fall in a later nominal Test200. Existing loaders hard-code sorted order, fixed seeds, offsets and external caches.

**Required action:** Make every evaluation consume a versioned source manifest with explicit parent IDs. Register calibration-derived tables, whitening matrices, feature normalization, thresholds, retrieval anchors and cached receiver endpoints as data-dependent artifacts.

Evidence: `B/experiments/routeB-swin-nq-uclr-20261221/configs/swin_nested_template.json`, `L/src/l1l2_core/datasets.py`, `T/src/tier12_common/data.py`.

## P0 — 3. PHY drift can manufacture apparent scientific gains

**Evidence:** Earlier strong claims weaken or reverse under best-measured-anchor, equal-energy TDMA, equal-information analytical control, equal-overhead HARQ and matched PNOMA.

**Required action:** Freeze payload, pilot and feedback costs, realized transmit energy, CSI availability, latency, channel realization, noise variance, decoder computation and failure handling for every comparison.

Sources include `A/var_comm_nomercy_audit_20261201/dir7a/dir7a_nomercy_summary.json`, `cm_sar_harq_jsac_20261215/REPORT_JSAC_zh.md` and `A/var_comm_pnoma_matched_20261127/REPORT_zh.md`.

## P1 — 4. Several proposed mechanisms are already heavily exhausted

The following families should receive an automatic historical novelty review:

- Phase recovery from codec self-consistency and latent statistics.
- Scalar versus vector SNR or diffusion time.
- Prefix ordering, packet nesting and low-bit spectrum feedback.
- Discrete protection versus continuous regression.
- Generative spatial gates and hallucination suppression.
- LDPC failed-packet posterior recovery.
- HDA superposition, QAM codebook relabeling and blind burst suppression.
- Receiver-memory queries, semantic retransmission and temporal evidence allocation.

**Required action:** Demand a proposal-specific statement explaining the new intervention, new falsifiable prediction and strongest historical counterexample. A new architecture or channel distribution alone is insufficient evidence of a new scientific question.

Evidence: Sections 1.2–1.4, especially `L/docs/FINAL_GOOD_STORY_SYNTHESIS_zh.md`, `T/docs/REPORT_TIER12_GOOD_STORY_zh.md` and `A/receiver_memory/STATE.md`.

## P1 — 5. Effective sample size and pretraining overlap remain undercontrolled

Correlated crops, multiple channel draws, repeated seeds, paired users, consecutive frames, repeated human participants and common foundation-model priors can inflate confidence.

**Required action:** Bootstrap at the highest defensible independent unit.

| Task | Recommended independent unit |
|---|---|
| Image reconstruction | Original source image or near-duplicate cluster |
| Multiuser communication | Disjoint user group |
| Image-text | Original image and all associated captions |
| Video | Source sequence |
| Wearable and human-activity tasks | Participant |
| Measured wireless data | Independent site, trajectory or capture session |

Report foundation-model pretraining provenance independently from experiment-level source isolation.

---

## Final disposition for the research lead

| Round 1 decision | Recommendation |
|---|---|
| Existing Common500, Test500, Ext400, Clean300 | Development, regression, historical comparison |
| Kodak24 | Regression and qualitative comparison |
| Previously selected COCO/OpenImages subsets | Development and stress testing |
| Resized640 parts 1 and 2 | Quarantine pending complete source mapping |
| Existing DAVIS/Xiph suites | Video development and historical comparison |
| Unregistered remaining local images | Candidate confirmation pool after deduplication |
| New task-specific datasets | Prefer for genuinely independent confirmation |
| Claims based on new channel seeds over old images | Require explicit source-reuse disclosure |

**Audit limitations:** This was a targeted read-only audit. The numerical intersection checks above were performed directly where indicated. The project inventory covers the requested repositories and principal related research lineages, but the complete workspace-wide checkpoint crawl did not finish. Consequently, the listed checkpoint inventory is a verified lower bound. Some historical assets are registered outside the permitted root, and complete perceptual deduplication, foundation-model membership verification, dataset licensing review and full GPU reproducibility remain outstanding.

The lead's `code/var-comm-semcom-lead-20261227/DATASETS.csv` contained only its header when inspected. The registry above provides an initial evidence-based population for that file without modifying the lead's workspace.