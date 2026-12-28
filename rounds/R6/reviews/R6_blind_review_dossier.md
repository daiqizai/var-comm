# Round 6 — Anonymized Blind Adversarial Review Dossier

You are an **independent, brutally honest hostile reviewer** evaluating **6 anonymized candidate research directions** (`Blind-1` through `Blind-6`, shuffled order, NO track labels, NO initial rankings).

## Review Mandate
For EACH of `Blind-1` through `Blind-6`, you MUST:
1. Identify the **simplest mundane explanation** (what ordinary compression, coding, linear algebra, calibration, or systems trick explains the claimed effect away?).
2. Construct the **single deadliest equal-resource baseline** (equal total bits in BOTH directions, equal energy, calibrated continuous posterior, free causal transport ACK / channel history, optimal classical/progressive coding).
3. Design the **cheapest decisive falsification experiment** executable rapidly on our hardware (fast CPUs + A800 GPUs with frozen `SD1.5 fp16` KL-f8 VAE, `DINOv2-wReg-B`, `RAE DINOv2 GANv3 decoder`, `SwinJSCC`, `RAFT-small`, `VGGT-1B`; lightweight public datasets via HF/GitHub — NO heavy multi-GB downloads or training until the core phenomenon is proved!).
4. Convert disagreements into **sharp quantitative pass/kill gates** that survive **graded continuous metrics** (NO brittle exact-match-only effects!).
5. Score each candidate out of 40 across:
   - Scientific Clarity & 3-Min Explainability (0–10)
   - Resistance to Equal-Resource Strong Baselines & Prior Art (0–10)
   - Cheap Falsifiability & Immediate Real-Data Feasibility (0–10)
   - PhD-Level Depth & Source-AI / Channel-Adaptive Fit (0–10)
6. Deliver a ruthless final selection: **advance at most 4** (you are explicitly encouraged to advance only 2 or 3 — or 0 — if weak; NEVER pad slots!). State exact non-negotiable dev PASS/KILL gates for every advanced candidate.

---

## `Blind-1`: When Redundancy Beats Synergy (PID Asymmetric Multimodal Channel Reversal)
- **Question**: Over two distributed multimodal lanes with CONSTANT aggregate BEC capacity ($h + 2l = 1.9$, 1 reliable symbol at prob $h$, 2 symbols at prob $l$) and delayed task query under proper Brier skill ($U = 1 - 4\mathbb{E}[(Y-\hat p)^2]$), can making the reliable lane *even more* reliable cause the Bayes-optimal system to **abandon a 45%-probable synergistic cross-modal question** (`A XOR D`) and **reverse which modality owns the reliable lane**, increasing aggregate utility while collapsing cross-modal reasoning to 0%?
- **Exact Analytical Check Claimed**: Exhaustive enumeration of `1,266,976` nonlinear Boolean encoders over Visual `(A,R)` and Table `(C,D,R)` with question weights `(A: 7.5%, C: 27.5%, R: 20%, A^D: 45%)` shows optimal owner flips from Visual (`h=0.80, l=0.55: 0.40925 vs 0.39738`, 44% synergy) to Table (`h=0.99, l=0.455: 0.41292 vs 0.40208`, 0% synergy, 70.05% redundancy) crossing at $h^* \approx 0.9415$.
- **Closest 2026 Literature**: `SC-DJSCC` (`arXiv:2611.00648v1`, Oct 2026 full-text verified — explicitly rewards synergistic symbols over wireless links!) and `Asymmetric Multimodal Learning / D-JEPA` (`arXiv:2611.16639v3`, Nov 2026 full-text verified). Directly challenges `SC-DJSCC` under extreme asymmetry!
- **Proposed Cheapest Test**: Verify the 1,266,976-encoder enumeration + build realistic multimodal chart-and-table comparison tasks from real public numerical tables (`ChartQA` / `ChartNet`) with PCA-VQ, UEP, parity/MDS, and `SC-DJSCC`-style synergy-credited allocation across real numerical comparisons (NOT only engineered XOR!).

---

## `Blind-2`: Stereo Phase Coherence in Neural/Generative Compression
- **Question**: At fixed bitrate (256–1,024 bits), monocular latent MSE (within 5%), and LPIPS (within 0.01), does the **relative sub-stride spatial sampling phase** $k \in \{0..s-1\}$ of a frozen stride-$s$ neural autoencoder (`SD1.5` KL-f8 VAE, $s=8$) control cross-view error covariance $\mathbb{E}[(\hat d-d)^2]=2\sigma^2(1-\rho)$ and induce a stride-periodic disparity error $D_{\text{disp}}(d, k) \approx C + A[1-\cos(2\pi(d-k)/s)]$?
- **Closest Literature**: `Alias-Free Latent Diffusion` (`2503.09419`, CVPR 2025 full-text verified — single-image shift equivariance) + `Task-Oriented Stereo 3D SemCom` (`2502.12735v1`, full-text verified — optical flow semantic alignment). Neither tests cross-view stride-periodic disparity error covariance.
- **Proposed Cheapest Test**: Frozen `SD1.5` KL-f8 VAE (already on disk!) + PCA/product-VQ on stereo crop pairs; intervene ONLY on right-view sub-stride shift $k \in \{0..7\}$ (undoing shift after decoding); measure whether excess disparity MSE shifts periodically with $k$, vs direct disparity estimation from compressed latents, joint stereo PCA-VQ, and disparity-compensated residual VQ!

---

## `Blind-3`: Receiver-Directed 6-DoF Pose Observability Feedback
- **Question**: In point-to-plane 3D registration where the remote receiver holds a private accumulated map and pose information matrix $H_{\text{rx}} = H_{\text{prior}} + \sum w_i J_i^\top J_i$, can transmitting 6–12 bits identifying the weakest eigenvector $v_{\min}$ improve translation RMSE by $\ge 10\%$ over spending those exact same bits on extra depth samples, source-only D-optimal/min-eigenvalue ICP sampling, or FEC?
- **Exact Analytical Check Claimed**: Toy 2D diagonal $H_{\text{rx}} = \text{diag}(1, 25)$ with 8 unit measurements: balanced `4+4` gives RMS uncertainty `0.4842`, 7 weak + 1 charged feedback equivalent gives `0.4062` (`-16.1%`), rotating feedback direction by angle $\theta$ degrades weak-axis info as $\cos^2\theta$.
- **Closest 2026 Literature**: `Re2CoDrive` (`arXiv:2612.38325v1`, Dec 2026 full-text verified — receiver-directed utility-aware evidence acquisition in cooperative driving) + Gelfand et al. (2003) *Geometrically Stable Sampling for ICP* + `X-ICP` (`2211.16335`).
- **Proposed Cheapest Test**: CPU depth-only registration simulator on RGB-D scenes (`7-Scenes` / synthetic+real depth maps), rotating feedback vector by $\theta \in \{0^\circ..90^\circ\}$ against source-only geometrically stable sampling & equal-bit extra depth points.

---

## `Blind-4`: Continuous High-Rate Multi-Task Non-Refinability using Free ACK History
- **Question**: At realistic continuous neural bitrates (`128–512` bits) under **graded continuous MSE/cross-entropy losses** and using **ONLY free causally available transport ACK history** (ZERO extra feedback bits!), when does predicting early truncation ($H_F$: 94% early vs $H_S$: 2% early, marginal 25% early) make ANY history-independent progressive/Matryoshka encoder strictly suboptimal against a history-switched continuous representation?
- **Exact Analytical Check Claimed**: Continuous independent Gaussian tasks $A, B \sim \mathcal{N}(0, I_{128})$, $L_{\text{short}} = D_A + \frac{1}{16}D_B$, $L_{\text{long}} = D_B + \frac{1}{16}D_A$ (same utility function across all channel regimes!): ANY history-independent progressive encoder satisfies $L_{\text{fixed}} \ge 0.245566$, whereas ACK-history switching achieves $\le 0.19700$ at `128/256` bits (**-19.7% relative MSE**; `-22.0%` at `256/512` bits!).
- **Closest 2026 Literature**: `Matryoshka Semantic Learning` (`arXiv:2612.29112v1`, Dec 2026 full-text verified) + Equitz & Cover (1991) + Vector Successive Refinement. Explicitly acknowledges an adaptive Matryoshka/PCA-VQ encoder given the SAME free ACK history can match linear switching, so the neural claim requires sample-dependent task-subspace overlap!
- **Proposed Cheapest Test**: Frozen `DINOv2` features on real multi-task visual benchmarks (e.g., depth + semantics on `NYU Depth V2` or multi-task real images/attributes/tables), fitting continuous linear/MLP task heads, quantizing via product-VQ at `32..512` bits, comparing fixed optimal progressive prefix vs ACK-history-switched linear & sample-adaptive encoders under a shuffled-history intervention!

---

## `Blind-5`: Rate–Distortion–Geometric Validity on Continuous Manifolds ($S^1 / SO(3)$)
- **Question**: Under **continuous squared chordal error** and **optimal Bayesian decoding**, can two neural quantizers with **IDENTICAL optimal unrestricted continuous MSE** ($D_{\text{free}} = 1 - \mathbb{E}[r^2]$) nevertheless exhibit dramatically different optimal **physically valid manifold reconstruction MSE** ($D_{\text{valid}} = 2(1 - \mathbb{E}[r])$) because they induce different distributions of posterior concentration $r = \|\mathbb{E}[U\mid M]\|$?
- **Exact Analytical Result Claimed**: Exact identities on $S^1$: $D_{\text{valid}} - D_{\text{free}} = \mathbb{E}[(1-r)^2]$; on $SO(3)$: $D_{\text{valid}} - D_{\text{free}} = \mathbb{E}[\operatorname{dist}^2(\mathbb{E}[R\mid M], SO(3))]$. Codec A ($r=\sqrt{0.8}$ always) vs Codec B ($r=1$ for 80%, $r=0$ for 20%) have IDENTICAL unrestricted Bayes MSE `0.200`, yet optimal valid-manifold MSE is `0.211` vs `0.400` (**+89% higher**)! Furthermore, for exact conditional posterior sampling, $D_{\text{sample}} = 2 D_{\text{free}}$ (separation vanishes completely — sharp negative control!).
- **Closest Literature**: Yan et al. (ICML 2022) RDP theory; Murphy et al. (ICML 2021) *Implicit-PDF*; **0** 2025–2026 arXiv papers on finite-rate quantizer concentration geometry for manifold validity.
- **Proposed Cheapest Test**: Phase I controlled 3D/2D orientation ensemble with exact Bayesian posterior + frozen `DINOv2`/VAE features & product-VQ at 32–512 bits, intervening ONLY on the quantizer partition objective ($J_{\text{free}} = D_z + \lambda \sum p_c (1-\|\mu_c\|^2)$ vs $J_{\text{valid}} = D_z + \lambda \sum p_c 2(1-\|\mu_c\|)$), comparing matched-$D_{\text{free}}$ curves, exact posterior sampling negative control, and explicit quantized pose + appearance residual baseline!

---

## `Blind-6`: Communicating Border Ownership across Video Packet Blackouts
- **Question**: Since two opposite foreground/background depth orderings produce the **EXACT same instantaneous optical flow field**, when a video stream experiences multi-frame packet blackouts (bursty vs dispersed at matched 25% loss), does transmitting boundary foreground ownership beat refining instantaneous boundary position or flow vectors, with boundary EPE scaling as $\mathbb{E}[\text{EPE}_{\text{boundary}}(h)] \approx q \frac{L}{A} h \|\Delta u\|_2 |n^\top \Delta u| \propto |\cos\theta|$?
- **Exact Analytical Check Claimed**: Toy 1-bit enhancement (`||Δu||=8`, `L/A=1/128`, `q=0.5`): position refinement wins at $h=0$ (`0.000` vs `0.125`), ownership refinement wins for all $h \ge 1$ (`0.125` vs `0.250 / 0.500 / 1.000` at $h=1,2,4$). Rotating relative motion from normal ($\theta=0^\circ$) to tangential ($\theta=90^\circ$) scales gain as $|\cos\theta|$.
- **Closest Literature**: Zhou et al. (2000) *Border Ownership*; Wang & Adelson (1994) *Layered Motion*; **0** 2025–2026 semantic communication arXiv papers.
- **Proposed Cheapest Test**: Stage A exact two-layer translating occlusion benchmark verifying $h$-crossover & $|\cos\theta|$ law; Stage B frozen optical-flow (`RAFT-small`, already on disk!) + stereo/depth sequences comparing ownership coding (charging full polyline contour bits!) vs direct flow quantization, layered depth-ordered codec, and temporal extrapolation from decoded history!
