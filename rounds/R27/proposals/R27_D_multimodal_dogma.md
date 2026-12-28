# R27-D — Independent Divergence

Four proposed counterexamples under explicit communication constraints. Each targets a frozen, publicly available pretrained model and an executable, ground-truth-based evaluation.

**Epistemic status:** These are falsifiable research hypotheses. The model architectures and dataset availability are documented. The predicted anomalies remain experimentally unverified.

## R27-D1 — Video: Receiving more frames destroys object permanence

1. **Common dogma & predicted anomaly**  
   Higher frame delivery rates improve video object segmentation by reducing temporal uncertainty.

   **Counterexample:** During prolonged occlusion, delivering every frame may produce worse post-occlusion segmentation than deliberately dropping intermediate frames. [SAM 2.1 Tiny](https://github.com/facebookresearch/sam2/blob/main/sam2/configs/sam2.1/sam2.1_hiera_t.yaml) has seven spatial memory slots, with recent non-conditioning frames selected according to its [memory implementation](https://github.com/facebookresearch/sam2/blob/main/sam2/modeling/sam2_base.py).

   Transmit independently encoded JPEG frames at fixed quality. Sweep the number of successfully delivered occlusion frames from 0–12 while preserving identical pre-occlusion history and reappearance frames. Predict a performance cliff around six delivered occlusion frames.

2. **Competing explanations**
   - **H1 — Memory eviction.** New observations displace useful pre-occlusion spatial features.
   - **H2 — Negative evidence accumulation.** Repeated absence predictions progressively suppress object recovery through erroneous state updates.

3. **Decisive discriminating intervention**  
   Deliver every frame, but reserve one non-conditioning spatial memory slot for the last visible observation. Separately vary the spatial memory horizon while retaining object-pointer handling. H1 predicts that the cliff moves with memory capacity and largely disappears with retention. H2 predicts residual degradation despite retention.

4. **Cheapest lethal baseline**  
   Increase SAM 2's evaluation-time memory stride without changing transmission. If this completely restores performance, ordinary receiver-side memory management captures the proposed communication advantage. Also reject the anomaly if dense delivery consistently wins on identical recovery frames.

5. **Public data & task-faithful metric**  
   [LVOS V2 validation](https://github.com/LingyiHongfd/LVOS), with public annotations and 140 validation videos. Measure mean J&F over the first five annotated visible frames following natural disappearance, recovery delay, and transmitted bytes. Use matched continuously visible intervals as controls. **Independent unit:** source video, with objects and occlusions nested within it.

---

## R27-D2 — Neural speech: Bursty enhancement losses beat evenly dispersed losses

1. **Common dogma & predicted anomaly**  
   Interleaving packet losses minimizes sustained corruption and improves downstream intelligibility.

   **Counterexample:** A frozen [24 kHz EnCodec](https://github.com/facebookresearch/encodec) receiver followed by [Whisper-small.en](https://huggingface.co/openai/whisper-small.en) may recognize speech more accurately when enhancement packets disappear in long contiguous bursts than when identical losses are evenly dispersed.

   Protect two residual vector quantization codebooks continuously and transmit six additional codebooks over an erasure-prone enhancement link. Deliver exactly one-third of enhancement packets.

   | Delivery pattern | High-quality interval | Base-only interval | Mean delivered codec payload |
   |---|---:|---:|---:|
   | Dispersed | 40 ms | 80 ms | 3 kbps |
   | Intermediate | 120 ms | 240 ms | 3 kbps |
   | Bursty | 400 ms | 800 ms | 3 kbps |

   Predict that intermediate or bursty delivery minimizes WER despite longer uninterrupted low-quality intervals.

2. **Competing explanations**
   - **H1 — Neural decoder transients.** Frequent changes in quantizer depth generate temporally extended synthesis artifacts.
   - **H2 — Recognition instability.** Rapid alternation between acoustic quality levels disrupts Whisper's representation even when synthesis transients are absent.

3. **Decisive discriminating intervention**  
   Compare native time-varying latent decoding against an offline diagnostic that independently decodes continuous full-rate and base-rate streams, then switches between their aligned log-Mel features using the same delivery masks. Disappearance of the reversal favors H1. Persistence favors H2. Randomize mask phase to average over phonetic alignment.

4. **Cheapest lethal baseline**  
   Transmit a constant four-codebook stream at 3 kbps. If it dominates every switching schedule, the scheduling benefit has limited practical value wherever the sender controls rate. Reject the reversal if dispersed delivery wins after phase averaging.

5. **Public data & task-faithful metric**  
   [LibriSpeech test-clean and test-other](https://openslr.org/12). Primary metric is normalized transcript WER, with deletion and substitution rates reported separately. Account for packet headers and equalize playout deadlines. **Independent unit:** speaker, with utterances and erasure phases nested within speaker.

---

## R27-D3 — 3D geometry: An extra coordinate bit makes LiDAR detection worse

1. **Common dogma & predicted anomaly**  
   Reducing coordinate quantization error monotonically improves downstream 3D perception.

   **Counterexample:** The pretrained [OpenPCDet PointPillars detector](https://github.com/open-mmlab/OpenPCDet) uses a [16 cm horizontal pillar grid](https://github.com/open-mmlab/OpenPCDet/blob/master/tools/cfgs/kitti_models/pointpillar.yaml). A finer transmission quantizer can disrupt pillar membership that a coarser, aligned quantizer preserves exactly.

   Quantize horizontal coordinates relative to the detector's grid origin using midpoint reconstruction. Hold point count, height and intensity constant.

   | Quantization step | Fixed-length joint XY payload | Preserves pillar identity |
   |---|---:|---|
   | 8 cm | 20 bits/point | Yes |
   | 6 cm | 21 bits/point | No |
   | 4 cm | 22 bits/point | Yes |

   The bit counts follow from jointly indexing the horizontal cells within the configured KITTI detection range.

   **Predicted reversal:** Coordinate MSE decreases monotonically, while detection accuracy follows \(AP_{20}>AP_{21}<AP_{22}\).

2. **Competing explanations**
   - **H1 — Discrete occupancy aliasing.** Crossing pillar boundaries changes neighborhood membership, point aggregation and the resulting bird's-eye-view representation.
   - **H2 — Continuous feature mismatch.** Quantization changes within-pillar offsets and learned point-feature distributions sufficiently to explain the degradation.

3. **Decisive discriminating intervention**  
   Perform a factorial diagnostic crossing original versus quantized pillar assignments with original versus quantized continuous coordinates. At 6 cm, restore original assignments while retaining quantized coordinates. Then introduce corrupted assignments while retaining original coordinates. H1 predicts that accuracy primarily follows assignment integrity. H2 predicts that it follows coordinate fidelity.

4. **Cheapest lethal baseline**  
   Compare against an aligned anisotropic 4 cm × 8 cm quantizer using the same 21-bit joint XY budget. Sweep quantizer origin as a second control. Reject the proposed mechanism if AP fails to track pillar migration or if the aligned 8 cm representation consistently loses to 6 cm.

5. **Public data & task-faithful metric**  
   [KITTI 3D object detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?benchmark=3d), standard OpenPCDet validation split. Primary metric is Car Moderate 3D AP at 40 recall positions and IoU 0.7. Secondary measurements include pedestrian/cyclist AP, pillar migration fraction and coordinate MSE. **Independent unit:** original driving sequence, with paired resampling by drive.

---

## R27-D4 — Interactive code agents: More truthful failure feedback reduces repair success

1. **Common dogma & predicted anomaly**  
   Returning additional correct diagnostic evidence improves an agent's ability to repair programs.

   **Counterexample:** A frozen [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) agent may produce less generalizable repairs when a reliable tool channel returns additional, distinct failures from an already represented failure family.

   Generate an initial solution once. Identify programs exhibiting two failure families, A and B, using deterministic execution traces. Compare one-round repair following these feedback packets.

   | Channel payload | Failure examples |
   |---|---|
   | Minimal | A₁, B₁ |
   | Expanded, balanced | A₁, B₁, A₂, B₂ |
   | Expanded, skewed | A₁, B₁, A₂, A₃ |

   All original evidence remains visible. Freeze generation budget and prohibit context truncation. Predict that expanded skewed feedback improves correction of A while reducing complete held-out correctness below the minimal packet.

2. **Competing explanations**
   - **H1 — Implicit frequency weighting.** The agent treats failure multiplicity as evidence of importance and sacrifices the minority failure family.
   - **H2 — Context interference.** Additional diagnostic tokens impair reasoning independently of their failure-family composition.

3. **Decisive discriminating intervention**  
   Match token lengths and randomize presentation order across balanced and skewed packets. Reverse the skew from A to B. H1 predicts that the neglected failure family switches correspondingly. H2 predicts comparable deterioration across equally long packets without a systematic family-specific reversal.

4. **Cheapest lethal baseline**  
   Return one representative failure per family plus explicit multiplicity counts. Also compare exact repetition against distinct failures within the same family. Reject the claim if the apparent degradation disappears after order and token-length matching, or if additional failures consistently improve complete correctness.

5. **Public data & task-faithful metric**  
   [EvalPlus HumanEval+ and MBPP+](https://github.com/evalplus/evalplus), using their expanded executable test suites. Partition tests into diagnostic and untouched evaluation pools before generating feedback. Measure complete held-out pass@1 after one repair, minority-family repair rate, regression rate and feedback bytes. **Independent unit:** programming problem, with initial samples, packet orders and repair generations nested within problem.

---

## Comparative research priority

| Rank | Candidate | Sharpest falsifiable signature | Initial experimental cost |
|---:|---|---|---|
| 1 | **D3 — LiDAR** | Higher coordinate precision produces an interior AP minimum | Low–moderate |
| 2 | **D1 — Video** | Recovery cliff moves with receiver memory capacity | Moderate |
| 3 | **D2 — Speech** | WER increases with loss dispersion at identical delivered payload | Low–moderate |
| 4 | **D4 — Agent** | Reversing feedback multiplicity reverses which failure is neglected | Moderate |

**D3 is the strongest first experiment.** Its discrete geometric mechanism exists independently of model performance, its bitrate ordering is explicit, and the proposed intervention can isolate occupancy corruption without retraining.

**D1 has the strongest temporal systems opportunity.** A capacity-dependent reversal would directly motivate memory-aware frame admission and communication scheduling.

Across all four, require paired uncertainty intervals, predefined reversal contrasts, and replication across independent source units. A negative result should terminate the corresponding hypothesis without requiring a newly trained communication model.