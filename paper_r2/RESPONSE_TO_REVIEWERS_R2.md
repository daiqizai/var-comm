# Response to the second-round review

**When Is a Partial Video Frame Worth Sending? State-Synchronized Progressive Lattice HARQ**

Dear Editor and Reviewer,

Thank you for identifying the central comparison. A progressive sender can spend a second allocation that a successful IR sender releases. We now credit that release, equalize the IR search space and ask how much continuity the remaining quality difference buys. Section and table numbers below refer to the revised manuscript. Frozen denotes S²-PLH and Prog denotes S²-PLH-Prog.

## Main comparisons

### M1. Power, cold start and native resolution

We expanded Xiph from 10 to 30 clips and DAVIS from 20 to 30, retaining 12 native HD clips. Section VI-D defines all-frame matched comparisons for holds, mean PSNR and P10. Each policy, suite and endpoint has its own Holm family of seven or two regimes. We report paired clip-then-seed bootstrap intervals, exact two-sided sign flips and crossed clip/seed REML. The 30-clip design allows adjusted probabilities below 0.01.

Frozen reduces holds in all eleven fading and blockage cells. All seven Xiph differences survive Holm adjustment at 0.01. The mean Xiph quality change is +0.027 dB. No matched Frozen quality contrast reaches significance. At A8 the hold estimate is −1.60 percentage points (pp), with bootstrap interval [−2.33, −0.96] and REML Wald interval [−2.20, −1.00]. See Table II and Fig. 3.

Table V separates DAVIS all-frame, scheduled P and late windows. The advantage persists beyond startup. We retained the fixed 14-picture windows. The archive audit found 31–127 original pictures per scene, but only the windows were evaluated. We have not run full-length DAVIS. On HD blockage, H.265 with reference selection (B3) has fewer held pictures than Frozen, 2.67 versus 6.06 per 48. Sections VII-E and VIII report this tradeoff.

### M2. Fair one-shot control

The earlier neural margin differed from the conventional margin. Sections VI-B and VII-B replace that comparison. A2-OLLA now shares the pilot penalty, static 1.95 dB or fading 1.25 + 7.5(1 − ρ²) dB margin, 5% thresholds and update limits with B2/B3. All 1,800 checked MCS choices and offsets agree. We also include A2-FBL. The former headline gain against A2 and the codec/protocol attribution have been removed.

## Mechanism and safety

### M3. Action symmetry and rescue

Both monolithic IR controls search η = 0.50, 0.57, 0.67 and 0.75 and permit one through four intra stages. Table II compares nominal and separately matched peaks. At A8 the hold rates for A3, NoRescue, Frozen and Prog are 4.69%, 3.26%, 3.11% and 2.40%. NoRescue keeps the Prog weights and stops on a split NACK. Adding rescue to that policy saves 1.03 pp and gains 0.175 dB on average across Xiph. The A3-to-NoRescue step also changes weights. We have no frozen NoRescue factorial cell. Table IV isolates parent selection separately.

### M4. Feedback drift and ablations

We withdraw the earlier explanation attributing the static loss to a physical advantage of whole-frame delivery. Section V-D derives the variance ratio multiplying the first-bit posterior shift. Constant observations drive process variance to zero on the second observation. Subsequent corrections decay by a factor of 0.82. The archived static peak was +0.951 dB, so lowering the +6 dB cap alone would miss the cause.

With 120 forced ACKs the old residual reaches +3.065 dB and the revised residual falls below 10⁻¹² dB. On the paired ten-clip replay, the full revision reduces holds from 18.40 to 0.30 at 9 dB. Figure 4 and Table III show monotone mean quality over SNR and grant on the expanded suite. Static hold counts need not be monotone.

The old fixed-variance, no-IR and zero-horizon settings sometimes won. We removed claims that every component independently helps. The revised controls vary one-shot prediction, IR, rescue, codec and CSI. Current CSI still adds 0.56 dB to Prog at A8 and worsens holds in blockage. The full historical component grid was not rerun with the revised controller.

### M5.1 and M5.2. Guard benefit and width

Across 115,200 feedback frames all widths have zero silent drift. The untagged path incurs 1,246 invalid terminations and 52% more holds than CRC-16. Eight bits also gave zero invalid terminations. We replaced the cryptographic tag with CRC-16-CCITT and size it by exposure in Section IV-C. The synthetic wrong-probe frequency gives 0.106 expected collisions per hour at 30 frames/s under uniform syndromes. A target of 0.001 would require 23 bits. A collision can still fail termination.

## State, novelty and physical scope

### M5.3 and M5.4. Cross-device errors

Section III-D replaces synthetic perturbations with actual A800 and Xeon replay. Native FP32 GPU-to-CPU decoding gives 534 invalid terminations and 306 silent mismatches in 840 attempts. Boundary-only rounding gives 783 and 57. With shared inputs, TF32 changes 854 intra and 113 inter index positions relative to CPU. Native FP32 synthesis changes 41 picture and 79 feature entries on the inter probe after rounding. These counts measure the operations that affect the decoder directly. We did not test consumer GPUs or multiple library versions.

### M5.5 and M5.6. Clean feedback and recovery

After an update fails, the sender can roll back to the receiver's previous slot. With no tag the receiver tries its active slot even if the sequence differs. Correctly reported detail loss alone succeeded in all five real probes. False detail ACKs and rollback each failed in all five untagged probes. Guarded decoding rejected the former and recovered the latter (Section VII-D).

Proposition 1 and Algorithm 1 require the intended parent on acceptance. Arbitrary feedback can leave the rings different. We checked 78 states and 1,248 transitions and observed no unsafe accepts in 100,000 randomized steps. Under a clean suffix, three failed probes force an intra attempt next. Continued feedback errors or intra loss can delay delivery indefinitely. The simulation records 19,506 immediate inter recoveries and 980, 227 and 231 cases requiring one, two or three failures before refresh.

### M6. Contribution and test of the price

Sections II and IV connect successive refinement, scalable coding, video-aware HARQ, NEWPRED, picture hashes, deterministic entropy networks and GRACE. The contribution is the reference that a partial delivery can safely commit and the resource price of obtaining it. We use standard ACK semantics. Direct analog JSCC changes the block and feedback interface. The new erasure-trained control operates on the same digital packets. We did not port GRACE or add conventional motion concealment.

Table I contrasts BaseMAP, decoder-only LCA and joint tuning. The 1.81-million-parameter adapter changes base BD-rate by −0.015%. Joint tuning with no additional parameters changes it by −21.06% at a full BD-rate cost of +2.71%. The null decoder result supports limited recoverable information at fixed prefix without proving Bayes optimality. Table III and Question 8 test the common-cost prediction against the adaptive policies.

## Timing, coding and presentation

### M7. Timing, source closure and calibration

Sections III-A and VIII-A separate the 0.5 ms NR slot, a feasible illustrative 2–5 ms radio exchange, a 33.3 ms picture budget and the 2 ms channel sample. The stages share a snapshot. CSI age is one to three samples. The model uses a single user and fixed rank two. No scheduler or delayed source-report pipeline is simulated.

Table I-C reports eager GPU and CPU times. The common CPU path needs 54.36 ms for full P decoding at 256 × 256. The earlier 720p timing used a research path without optimized inference kernels. Both the CPU path and that earlier HD path exceed a serial deadline. A late report would require waiting, an older confirmed reference or a refresh.

The 489,840-trial fit reduces original-grid log BLER RMSE from 2.608 to 0.151. Leaving out complete length pairs yields 0.655. We fit separate MCS curves and test length transfer across all 13 MCSs. Unseen-MCS extrapolation was not evaluated. Table III extends to 4,096 REs. B3 overtakes Frozen at that A8 grant, 33.67 versus 33.05 dB.

### M8. Conventional comparisons

Sections VI-B and VII-A identify the single-reference low-delay settings and charge restart overhead. We separate VVEnc medium source coding from fast wireless operation and give B6 only the common seed. We attribute error-free efficiency to DCVC-RT and use B3 for the wireless rate comparison. All arms repeat an entirely missing frame. Conditional completion requires an actual prefix. B5 supplies a conventional two-stage control.

### Minor 1. Abstract

We lead with state disagreement and a playback deadline. The abstract separates continuity from mean quality and omits internal arm labels.

### Minor 2. Terminology

Section I defines the spatial checkerboard lattice. Section III-D defines silent drift. Section VI-A describes which clips informed each fit.

### Minor 3. Orthogonality and PPV

Section IV-D cites Kay for the conditional mean. Section V-A states the omitted third-order logarithmic term.

### Minor 4. Citations

Chen and Fossorier support normalized decoding. Caire and Tuninetti support HARQ analysis. We distinguish the 3GPP specifications from Richardson and Kudekar's LDPC article.

## Additional revisions

### Minor 5. Timing table and algorithm

Table I-C gives batch, resolution, units and operation. Algorithm 1 specifies the two reference rings, validation order and refresh counter.

### Minor 6. Rounding

We replaced the old relative range with percentage-point differences calculated before rounding. For A6 the new Frozen difference is −2.1481 pp.

### Minor 7. Static B3 and B5

Sections VI-B and VII-C explain their identical full-grant AWGN action.

### Minor 8. Common support

The Fig. 2 caption now gives the common quality interval width. On the new A8 curves this is 6.59 dB using unrounded endpoints.

### Minor 9. Base quality

Section VII-A distinguishes repeated base-only prediction from a paired partial update with a common parent. The former compounds reference loss.

### Minor 10. Perceptual metrics

Tables II and V include MS-SSIM and LPIPS across the three suites. The accompanying cohort CSV also includes static controls and sweeps.

### Minor 11. Previously examined material

Appendix A lists foreman, bus, city, coastguard, harbour, mobile, soccer, crew, football and hall_monitor. Removing these ten leaves hold savings of 0.68–2.10 pp across all seven Xiph regimes. Quality differences span −0.060 to +0.053 dB. The twelve HD clips were retained from the earlier evaluation. DAVIS retains the first ten of each source split. The manifest records the names in order.

### Minor 12. Hyperparameters

Sections V-D, V-E and VI-A identify synthetic probes, 40 fit clips and 20 development clips. We keep evaluation sweeps separate from fitting. Peak matching uses only resource totals.

### Minor 13. Mobility

Section VII-C relates nonmonotone speed and lag responses to sampled Clarke correlation.

### Minor 14. Temporal example

Figure 6 follows ParkJoy from frames 6 through 10 with the same crop, showing two parity rescues and the subsequent full picture.

### Minor 15. Access

We provide the manuscript source archive, frozen JSON inputs, derivation code and verification tools as a supplement. No anonymous public repository URL is available. The archive rebuilds the documents and analysis tables. Raw videos, model checkpoints and the full experiment runtime remain external.

## Section 5. Narrative

The title asks when a partial video frame is worth sending. The manuscript starts with a display deadline, identifies the state needed to use a partial picture and prices missing detail in units of a held frame. Figure 1 develops the boundary, Fig. 2 tests it and Fig. 3 compares the two operating points. The static control, heterogeneous replay and temporal example then show where the argument succeeds and where its assumptions matter.

## Section 6. Direct answers

### Question 1. What does one step represent?

One video picture consumes one consecutive 2 ms fading sample. Display time advances 33.3 ms. This is a correlation model with distinct clocks.

### Question 2. What remains against calibrated A2?

The earlier neural rule omitted the conventional margin. With the same OLLA, Frozen averages +0.022 dB across Xiph, ranging from −0.311 to +0.277 dB, with 2.54 pp more holds. The corrected one-shot baseline is competitive.

### Question 3. What remains after the four-way IR search?

Against IR-F, Frozen saves 0.76–2.15 pp and gains 0.003–0.052 dB on Xiph. Hold reductions pass Holm at 0.01 in all seven regimes. Mean quality differences do not.

### Question 4. Does the static explanation survive?

No. At 9 dB and 1,024 REs Frozen reaches 29.39 dB versus 28.79 for A2-OLLA and 29.48 for A3. A2-OLLA still has zero holds against 1.61% for Frozen.

### Question 5. What does the guard add?

It selects an older matching parent or rejects a missing parent before decoding. The observed advantage is fewer invalid decodes and fewer holds. Silent drift was zero even without a tag in the feedback experiment.

### Question 6. Does Q4.12 solve interoperability?

Boundary-only rounding leaves all native control attempts inexact. Shared priors, authoritative synthesis and Q4.12 together give zero invalid or silent outcomes in 20,240 checks.

### Question 7. How much comes from DAVIS startup?

All pictures belong to the first GOP. The first picture contributes −0.114/14 and −0.019/14 dB to the A8 and blockage mean gaps. Removing it increases the gains from 0.120 and 0.014 dB to 0.138 and 0.017 dB. From frame four they are 0.152 and 0.044 dB.

### Question 8. How often does the theorem predict the sign?

Using all frames in 18 cells, Frozen matches 13 quality and 10 hold signs. Prog matches 1 and 17. The measured hold change enters the margin directly. Joint tuning changes full quality, which the common-cost law holds fixed. Section VII-C gives the decomposition and the supplement includes every cell.
