# Panelist D · Cycle 6 · Round 21
## Cross-domain mechanism transfer and emerging modalities

My selection criterion is whether **channel impairment changes the meaning of the reconstructed object in a way that ordinary reconstruction distortion fails to capture**.

I would advance these four independent directions.

| Priority | Proposal | Imported mechanism | Scientific opportunity | Collapse risk |
|---|---|---|---|---|
| 1 | Contact-preserving 3D motion | Motor neuroscience | Geometrically accurate motion can be physically wrong | Medium |
| 2 | False conversational closure | Psycholinguistics | Plausible speech reconstruction can trigger incorrect interaction | Medium |
| 3 | Delayed visual memory repair | Distributed simulation | Expired information can retain future semantic value | Medium–high |
| 4 | Executable counterexample transmission | Program synthesis | Behavioral evidence can repair heterogeneous generative receivers | High |

All numerical thresholds below are proposed experimental go/no-go criteria, not reported results. The preliminary experiments assume locally available public benchmark samples and pretrained models. No experiments or dataset inspections were performed.

---

# D1. Contact-preserving transmission of dexterous 3D motion

**Source discipline — Motor neuroscience and computational biomechanics**

### 1. Three-minute scientific question

Humans can vary individual joint movements substantially while maintaining remarkably stable manipulation outcomes. The **uncontrolled manifold hypothesis** explains this through coordinated variation among redundant motor variables. [Latash et al., Motor Synergies and the Equilibrium-Point Hypothesis](https://pmc.ncbi.nlm.nih.gov/articles/PMC2921643/)

Can a neural communication system learn which combinations of hand, finger and object reconstruction errors are physically tolerable during manipulation?

Imagine transmitting a demonstration of someone opening scissors. A slightly displaced hand-object assembly may remain perfectly usable. A more accurate reconstruction in which the fingers slip through the handles may be useless.

**Proposed mechanism:** A channel-conditioned generative motion codec learns the allowable joint distribution of reconstruction errors from manipulation demonstrations. At low channel quality, it sacrifices motion dimensions that preserve the evolving interaction.

### 2. Concrete falsifiable prediction

Transmit two articulated hands and a manipulated object at 30 Hz, with a 100 ms decoding deadline and simulated bursts of two to four erased motion packets.

At matched bit budget and approximately matched mean joint-position error, a decoder preserving learned hand-object error correlations will reduce contact deviation by **at least 25%**, with particularly large gains during grasp transitions.

The critical challenge is that the relevant correlations change as the interaction evolves. A hand approaching an object, holding it and releasing it can occupy similar poses while requiring different reconstruction constraints.

### 3. Competing explanations

- **H1 — Motor synergy:** The conditional distribution of coordinated motion errors contains information about future physical consistency beyond instantaneous geometry.
- **H2 — Coordinate representation:** All apparent gains follow from encoding poses in object-relative coordinates and enforcing elementary geometric constraints.

### 4. Decisive single-variable intervention

Change only the **temporal conditioning used to estimate permissible error correlations**.

Compare a covariance model conditioned on the true preceding motion history against one conditioned on a different history matched for current pose, contact geometry and object articulation.

Keep error magnitude, instantaneous contact constraints, channel trace and decoder capacity fixed.

H1 predicts that genuine history matters most near impending contact changes.

### 5. Cheapest fail-fast falsifier

**Budget — 10–15 CPU-min.**

- Select 50 short approach, grasp and release windows.
- Estimate local motion covariance using nearest-neighbor trajectories.
- Simulate equal-energy reconstruction perturbations under correct-history and shuffled-history covariance models.
- Measure contact error over the following three frames, including a geometric projection baseline.

**Kill if** correct-history conditioning improves future contact deviation by less than 10% over geometric projection at matched pose error.

This avoids spending GPU time training a sophisticated codec for a phenomenon already explained by geometry.

### 6. Dataset, independent unit and metrics

**[ARCTIC, CVPR 2023](https://arctic.is.tue.mpg.de/)** contains 2.1 million video frames with articulated object meshes, bimanual hand meshes and dynamic contact information.

- **Independent unit:** Manipulation sequence, grouped by subject and object.
- **Primary metric:** Contact deviation in millimeters using the benchmark's contact pairs.
- **Secondary metrics:** Contact onset/offset timing error, penetration, articulation error, acceleration error and joint-position error.
- **Generalization:** Held-out subjects and object categories.

### 7. Deadliest classical baseline

Object-relative skeletal delta coding + adaptive quantization + strong FEC + inverse-kinematics contact projection.

Also test explicit grasp-state transmission and protected object articulation parameters.

**Honest vulnerability:** If object-relative coordinates and conventional constrained optimization close the gap, this becomes a motion-compression engineering paper. The PhD opportunity depends on discovering history-dependent interaction constraints that simple contact projection cannot recover.

**My assessment:** Strongest proposal. It offers a clear physical phenomenon, inexpensive falsification and a natural application for conditional flow matching.

---

# D2. Can packet concealment accidentally tell someone to interrupt?

**Source discipline — Psycholinguistics and conversational pragmatics**

### 1. Three-minute scientific question

Speech carries information about **who should speak next**, in addition to lexical content.

Psycholinguistic experiments and Voice Activity Projection research show that listeners exploit prosody when anticipating turn changes. [Ekstedt & Skantze, SIGDIAL 2022](https://aclanthology.org/2022.sigdial-1.51/)

Suppose the last part of a spoken phrase disappears. A generative speech decoder reconstructs an intelligible, natural-sounding ending, but inadvertently produces an intonation pattern suggesting that the speaker has finished.

Can a better-sounding reconstruction cause a worse conversation?

**Proposed mechanism:** A channel-conditioned neural audio decoder represents uncertainty over conversational continuation. During packet loss, it generates speech that preserves the evidence available for deciding whether the speaker intends to continue.

### 2. Concrete falsifiable prediction

Use full-duplex English conversation transmitted through an RVQ speech codec, with 60–120 ms packet-loss bursts around potential turn boundaries and a fixed 120 ms playout budget.

Among genuine mid-turn pauses, conventional generative packet-loss concealment will produce more false end-of-turn decisions than a decoder trained to preserve conversational continuation probabilities, even when WER and perceptual quality are comparable.

Target **20% relative reduction in false interruptions**, with matched true end-of-turn recall and decision latency.

### 3. Competing explanations

- **H1 — Pragmatic hallucination:** Generative concealment invents positive acoustic evidence of conversational closure.
- **H2 — Missing acoustic evidence:** The effect follows entirely from lost speech activity, silence length, energy reduction or ordinary intelligibility degradation.

### 4. Decisive single-variable intervention

Manipulate only the **direction of the reconstructed phrase-final F0 contour**.

Resynthesize the same concealed voiced segment with rising versus falling trajectories using the same pitch range, duration, phonetic content, energy envelope and subsequent silence.

Measure the change in end-of-turn decisions using an independent frozen turn-taking model.

The predicted effect should vary with conversational context. Neither contour should universally indicate closure.

### 5. Cheapest fail-fast falsifier

**Budget — 8–12 A800 GPU-min.**

- Sample 100 annotated mid-turn pauses and 100 true turn endings.
- Apply matched pitch-contour interventions to the final voiced region.
- Run a pretrained Voice Activity Projection model.
- Compare false end-of-turn rates at matched recall.

**Kill if** the intervention changes false-positive rates by less than two percentage points, or if an explicit silence-duration and energy model explains the entire effect.

A positive result establishes the perceptual mechanism. A subsequent experiment must establish that actual packet concealment produces the harmful contours.

### 6. Dataset, independent unit and metrics

**[TurnBench](https://www.sesame.com/journal/turnbench)** provides 30 hours of dual-channel English conversation from 53 speaker pairs, with explicit evaluation of genuine turn endings, mid-turn pauses, backchannels and interruptions.

- **Independent unit:** Speaker pair.
- **Primary metric:** False end-of-turn rate at fixed recall and latency.
- **Secondary metrics:** Missed interruptions, backchannel confusion, WER, perceptual speech quality and decision calibration.
- **Final validation:** Human listeners or a closed-loop conversational agent independent of the training evaluator.

### 7. Deadliest classical baseline

Opus with in-band FEC and packet-loss concealment, supplemented by protected pitch, energy and speech-activity information.

An even stronger bypass sends a quantized sender-side turn-taking posterior alongside conventional speech.

**Honest vulnerability:** If a tiny prosodic side channel or sender-side turn posterior solves the problem across listeners, the proposed neural communication system loses its justification.

The defensible scientific opportunity concerns **receiver-dependent pragmatic interpretation**. Different conversational partners possess different context, expectations and intended responses. The source must preserve reusable acoustic evidence while supporting intelligible playback.

**My assessment:** Best option for a rapid speech-native research program. The possibility that improving perceptual quality worsens interaction is especially compelling.

---

# D3. Can an expired video packet repair the future?

**Source discipline — Optimistic distributed simulation and computational memory**

### 1. Three-minute scientific question

The [Time Warp mechanism in distributed simulation](https://ics.uci.edu/~cs230/reading/jefferson.pdf) allows a system to proceed speculatively and later undo computations affected by delayed information.

Streaming visual AI has a related problem. When a frame disappears during an occlusion, the receiver may hallucinate an object's identity and incorporate that hallucination into persistent tracking memory.

Even after perfect frames resume, the tracker can continue following the wrong object.

**Can information that arrives too late to display still be valuable enough to transmit?**

Proposed mechanism: A streaming neural video receiver distinguishes speculative memory from confirmed memory. A channel-adaptive source selects delayed evidence according to its predicted ability to correct future visual associations.

### 2. Concrete falsifiable prediction

Consider 25 fps video with an 80 ms display deadline, three-frame loss bursts and repair packets arriving 200–400 ms late.

At a fixed repair budget, transmitting selected evidence from an already expired frame will sometimes improve **future point tracking** more than spending the same bits refining the newest frame.

The crossover should be concentrated around occlusions, similar-looking distractors and object crossings.

### 3. Competing explanations

- **H1 — Persistent memory contamination:** Incorrect associations become embedded in the receiver's visual memory. Delayed historical evidence can reverse them.
- **H2 — Ordinary error propagation:** The problem follows from reduced image quality or predictive video reference drift. A current refresh is equally effective.

### 4. Decisive single-variable intervention

After identical packet losses, change only **whether the late evidence is allowed to revise previously written tracking memory**.

Both conditions receive the identical delayed packet and identical subsequent decoded frames.

- Control incorporates the evidence as a current observation.
- Treatment revises the affected historical memory entries and replays their dependent updates.

Score exclusively frames occurring after the repair arrives. Previously displayed frames remain immutable.

### 5. Cheapest fail-fast falsifier

**Budget — 10–15 A800 GPU-min.**

- Select 20 short occlusion or crossing windows.
- Use a frozen online point tracker with cached features and checkpointed state.
- Conceal three consecutive frames through frame repetition.
- Compare ordinary continuation with delayed checkpoint restoration and replay.
- Include a current-frame refresh control.

**Kill if** delayed repair improves future Average Jaccard by less than three absolute points, or if a current-frame refresh provides equivalent recovery.

This pilot tests whether there is any meaningful historical information worth designing a new source representation around.

### 6. Dataset, independent unit and metrics

**[TAP-Vid-DAVIS, NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/file/58168e8a92994655d6da3939e7cc0918-Paper-Datasets_and_Benchmarks.pdf)** provides real videos with annotated point trajectories and occlusions. [CoTracker](https://co-tracker.github.io/) provides a relevant online tracking architecture.

- **Independent unit:** Original video.
- **Primary metric:** Average Jaccard over the next 1–2 seconds after repair arrival.
- **Secondary metrics:** Occlusion accuracy, trajectory recovery time and accumulated post-repair tracking error.
- **Essential constraint:** Tracking queries are chosen independently of the sender, preventing direct transmission of the evaluated coordinates.

### 7. Deadliest classical baseline

HEVC/AV1 with intra-refresh, unequal error protection and retransmission, combined with checkpoint replay or conventional out-of-sequence measurement processing.

Also test transmitting sparse feature tracks, object descriptors and compressed optical flow.

**Honest vulnerability:** Rollback itself is an established algorithm. A paper demonstrating that checkpoint replay helps would be insufficient.

The scientific contribution requires learning **which historical visual evidence has persistent causal influence on unknown future queries**, under a limited repair budget. The source must predict that value without knowing the exact receiver task or memory state.

**My assessment:** Strong streaming-video direction, provided the research centers on learned historical evidence selection. Otherwise it risks becoming conventional delayed-state correction.

---

# D4. Teaching a remote generative decoder through executable counterexamples

**Source discipline — Programming by example and oracle-guided program synthesis**

### 1. Three-minute scientific question

In [oracle-guided program synthesis](https://www.microsoft.com/en-us/research/publication/oracle-guided-component-based-program-synthesis/), a learner selects inputs that distinguish competing implementations. An oracle supplies the intended behavior on those inputs.

Transfer this mechanism to communication between heterogeneous AI agents.

A sender possesses a working data transformation or software function. Several remote agents possess different, imperfect implementations generated by their local models. The link is too constrained to transfer the entire implementation before execution.

**Can the sender communicate behavioral evidence that enables receivers to synthesize correct implementations, even when none initially possesses the correct program?**

### 2. Concrete falsifiable prediction

Transmit executable Python function semantics in a multicast setting using three independently erasable packets of 32 bytes each, with no retransmission.

Receivers have different small code models, candidate programs and generation histories.

A learned sender selects input-output witnesses that expose likely implementation mistakes across the receiver population. Receivers regenerate or repair their programs from the surviving evidence.

Prediction: The mechanism improves held-out execution success by at least **10 percentage points** over budget-matched randomly selected examples and compressed source fragments, particularly when the correct implementation is absent from the receiver's original candidate set.

### 3. Competing explanations

- **H1 — Behavioral teaching:** Carefully chosen examples reveal the structure of missing executable semantics and enable genuinely new repairs.
- **H2 — Candidate identification:** Examples merely distinguish a correct implementation already available at the receiver. A short behavioral fingerprint would work equally well.

### 4. Decisive single-variable intervention

Change only **whether an executable correct candidate is present in the receiver's initial candidate pool**.

Construct matched pools with equivalent size, initial test-pass statistics and approximate syntactic diversity.

Apply identical communication budgets and receiver repair procedures.

H1 predicts a continuing benefit when all initial candidates are incorrect. H2 predicts that the advantage largely disappears.

### 5. Cheapest fail-fast falsifier

**Budget — 12–15 A800 GPU-min.**

- Select 12 short deterministic Python tasks.
- Construct four plausible incorrect implementations per task.
- Use a small pretrained code model with bounded generation length and one repair attempt.
- Compare discriminative witnesses against random examples and behavioral fingerprints.
- Evaluate repaired implementations on strictly withheld tests in an isolated execution environment.

**Kill if** discriminative witnesses fail to repair at least two additional tasks relative to the strongest baseline when correct candidates are absent.

This is a deliberately aggressive screening threshold for an expensive-to-pursue hypothesis.

### 6. Dataset, independent unit and metrics

**[HumanEval+ / EvalPlus, NeurIPS 2023](https://arxiv.org/abs/2305.01210)** provides substantially expanded execution tests for Python programming tasks.

- **Independent unit:** Programming problem, with related variants grouped together.
- **Primary metric:** Fraction of reconstructed programs passing all withheld tests.
- **Secondary metrics:** Worst-receiver success, bytes per successful repair, execution failures and robustness to packet subsets.
- **Leakage control:** Separate the witness-generation input family from evaluation inputs. Include freshly mutated target behaviors to detect benchmark memorization.

### 7. Deadliest classical baseline

Minified source or AST compression with FEC, shared-model entropy coding, compressed patches, behavioral fingerprints over shared probe inputs and candidate-list indices.

Every transmitted input, output, index and metadata field counts toward the communication budget.

**Honest vulnerability:** Extremely high. Small functions may compress completely into the available budget. A shared correct candidate makes identification trivial. Known evaluation queries invite direct-answer transmission.

The only defensible regime combines **heterogeneous receiver priors, missing correct candidates and previously unseen future inputs**. The receiver must reconstruct a reusable executable object.

**My assessment:** Highest novelty potential and highest probability of collapse. Worth one inexpensive screening experiment before substantial investment.

---

# Cross-proposal scientific comparison

| Dimension | D1 · 3D motion | D2 · Speech | D3 · Video | D4 · Code |
|---|---|---|---|---|
| Semantic object | Physical interaction | Conversational intent | Persistent visual identity | Executable behavior |
| Hidden failure | Broken contact | False floor transfer | Contaminated memory | Plausible wrong implementation |
| Imported mechanism | Motor equivalence | Turn projection | Speculative rollback | Distinguishing examples |
| Channel adaptation | Error covariance | Prosodic uncertainty | Historical repair value | Witness selection |
| AI research fit | Conditional flow matching | RVQ and generative speech | Neural video and memory | Generative program repair |
| Principal classical threat | Constrained geometry | Prosody side channel | Checkpoint replay | Compressed code or fingerprint |
| Recommended priority | **A** | **A** | **B+** | **Exploratory** |

## Final recommendation

I would prioritize **D1 and D2** for immediate falsification.

They share a particularly valuable scientific property: **a reconstruction can become more accurate according to conventional source-quality metrics while becoming less useful for its downstream purpose.**

D1 asks whether communication can preserve the physical relationships that make motion functional. D2 asks whether communication can preserve the conversational evidence that makes speech actionable.

Both provide a credible three-minute advisor pitch, direct access to source-side generative AI research, inexpensive initial tests and a meaningful role for channel adaptation without entering physical-layer engineering.