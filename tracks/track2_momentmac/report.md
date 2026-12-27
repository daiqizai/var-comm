# MomentMAC under anonymous two-image collisions

## What the benchmark shows

**Equal-energy TDMA achieved the highest mean PSNR in 24 of the 24 dataset and channel combinations.** At 10 dB AWGN it reached 20.61 dB across all pairs, compared with 17.65 dB for MomentMAC_Full. The corresponding DINO pair identity accuracies were 98.7% and 61.2%. Orthogonal scheduling is a substantial advantage when available.

**Among simultaneous methods, the conclusion depends on the metric.** Against unstructured PIT, Full gained pooled PSNR with positive 95% intervals at A5, A10, A15, A20. The advantage reversed under Rayleigh fading, where PIT led by 0.345 dB. PIT had higher pair identification accuracy at all five equal-gain SNRs despite larger pixel BindingGaps. At 20 dB Full reduced the pixel gap by 0.495 dB but lost 6.8 percentage points of pair identity accuracy.

**The edge comparison is inconclusive.** Full had a smaller mean pixel BindingGap than Local at all six pooled conditions, with the 95% interval excluding zero only at A0. Every pooled PSNR interval against Local included zero. Local retained higher mean DINO cosine in all six conditions. On hard COCO at 20 dB Full identified both sources in 42% of pairs versus 81% on random COCO. The algebraic argument alone cannot establish a visual binding gain.

A0, A5, A10, A15 and A20 denote equal-gain AWGN at the listed per-user dB values. R10 denotes independent Rayleigh amplitudes at 10 dB average SNR. The pooled view gives each of the 237 pairs equal weight. The 24 individual comparisons count four datasets at six channel conditions without counting the pool again.

| Comparator | Full higher PSNR / 24 | 95% CI above zero | Full lower pixel gap / 24 | Full higher pair ID / 24 | Pooled higher PSNR regimes |
| --- | --- | --- | --- | --- | --- |
| PIT | 17 | 4 | 23 | 2 | A0, A5, A10, A15, A20 |
| Local | 14 | 3 | 14 | 8 | A0, A5, A10, R10 |
| Random | 19 | 5 | 14 | 13 | A0, A5, A10, A15, A20, R10 |
| TDMA | 0 | 0 | 0 | 0 | — |

### Pooled PSNR differences in dB

Each cell gives Full minus the named comparator and the 95% paired bootstrap interval. Positive values favor Full.

| Channel | PIT | Local | Random | TDMA |
| --- | --- | --- | --- | --- |
| A0 | +0.0173 [-0.1432, +0.1771] | +0.1179 [-0.0385, +0.2669] | +0.0835 [+0.0030, +0.1638] | -2.3978 [-2.5584, -2.2416] |
| A5 | +0.2551 [+0.0683, +0.4444] | +0.1429 [-0.0373, +0.3229] | +0.1410 [+0.0367, +0.2502] | -2.7137 [-2.8977, -2.5415] |
| A10 | +0.3388 [+0.1342, +0.5493] | +0.0532 [-0.1635, +0.2546] | +0.1635 [+0.0222, +0.3122] | -2.9637 [-3.1688, -2.7773] |
| A15 | +0.4019 [+0.1851, +0.6235] | -0.0225 [-0.2420, +0.1906] | +0.1598 [-0.0002, +0.3176] | -3.0474 [-3.2595, -2.8422] |
| A20 | +0.4489 [+0.2202, +0.6751] | -0.0423 [-0.2774, +0.1892] | +0.1486 [-0.0160, +0.3200] | -3.0667 [-3.2804, -2.8624] |
| R10 | -0.3450 [-0.5301, -0.1516] | +0.0065 [-0.1953, +0.2137] | +0.1782 [+0.0341, +0.3256] | -2.9825 [-3.1889, -2.7727] |

Compared with frozen random projections, learning the moment rows gave a positive pooled PSNR difference with intervals excluding zero at A0, A5, A10, R10. All six pair identification intervals against the random baseline included zero.

### Exact PSNR wins by dataset

Entries use unrounded means. A dash indicates no qualifying regime. The confidence columns require the entire interval to lie on the indicated side of zero.

| Dataset | Comparator | Full higher | Full higher with CI | Comparator higher | Comparator higher with CI |
| --- | --- | --- | --- | --- | --- |
| COCO-Random100Pairs | PIT | A0, A5, A10, A15, A20 | A10, A15, A20 | R10 | R10 |
| COCO-Random100Pairs | Local | A0, A5, A10, A15, A20, R10 | A0, A5, A10 | — | — |
| COCO-Random100Pairs | Random | A0, A5, A10, A15, A20, R10 | A5, A10, A15, A20 | — | — |
| COCO-Random100Pairs | TDMA | — | — | A0, A5, A10, A15, A20, R10 | A0, A5, A10, A15, A20, R10 |
| COCO-HardSemantic50Pairs | PIT | A5, A10, A15, A20 | — | A0, R10 | R10 |
| COCO-HardSemantic50Pairs | Local | A0, A5, A10 | — | A15, A20, R10 | — |
| COCO-HardSemantic50Pairs | Random | A0, A5, A10, A15, R10 | R10 | A20 | — |
| COCO-HardSemantic50Pairs | TDMA | — | — | A0, A5, A10, A15, A20, R10 | A0, A5, A10, A15, A20, R10 |
| Kodak24-12Pairs | PIT | A0, A10, A15, A20 | — | A5, R10 | — |
| Kodak24-12Pairs | Local | A0, A10, A15, A20, R10 | — | A5 | — |
| Kodak24-12Pairs | Random | A0, R10 | — | A5, A10, A15, A20 | A10 |
| Kodak24-12Pairs | TDMA | — | — | A0, A5, A10, A15, A20, R10 | A0, A5, A10, A15, A20, R10 |
| ImageNet-75Pairs | PIT | A5, A10, A15, A20 | A20 | A0, R10 | — |
| ImageNet-75Pairs | Local | — | — | A0, A5, A10, A15, A20, R10 | — |
| ImageNet-75Pairs | Random | A0, A5, A10, A15, A20, R10 | — | — | — |
| ImageNet-75Pairs | TDMA | — | — | A0, A5, A10, A15, A20, R10 | A0, A5, A10, A15, A20, R10 |

### Does the edge branch improve binding?

Full minus Local, pooled by collision. Negative gaps and swap differences favor Full. Positive pair identity and DINO differences favor Full. Full trades two linear and two quadratic coordinates for four edge products. This comparison changes both the allocation and the interactions, so it cannot isolate a causal effect of edges alone.

| Channel | Pixel gap, dB | Latent gap, dB | Pixel swap | Pair ID | DINO |
| --- | --- | --- | --- | --- | --- |
| A0 | -0.0972 [-0.1883, -0.0031] | -0.0212 [-0.0658, +0.0242] | -0.0102 [-0.0271, +0.0064] | +0.0253 [-0.0422, +0.0886] | -0.0061 [-0.0112, -0.0015] |
| A5 | -0.0989 [-0.2083, +0.0070] | -0.0260 [-0.0975, +0.0423] | -0.0124 [-0.0303, +0.0049] | -0.0464 [-0.1224, +0.0253] | -0.0210 [-0.0313, -0.0108] |
| A10 | -0.0543 [-0.1877, +0.0844] | -0.0257 [-0.1191, +0.0705] | -0.0110 [-0.0290, +0.0067] | -0.0675 [-0.1435, +0.0000] | -0.0383 [-0.0531, -0.0240] |
| A15 | -0.0545 [-0.1889, +0.0841] | -0.0373 [-0.1487, +0.0718] | -0.0013 [-0.0198, +0.0168] | -0.0169 [-0.0886, +0.0506] | -0.0690 [-0.0874, -0.0519] |
| A20 | -0.0737 [-0.2178, +0.0679] | -0.0661 [-0.1857, +0.0517] | -0.0005 [-0.0188, +0.0181] | -0.0886 [-0.1519, -0.0295] | -0.0851 [-0.1042, -0.0667] |
| R10 | -0.0185 [-0.1234, +0.0866] | -0.0086 [-0.0862, +0.0676] | +0.0029 [-0.0149, +0.0200] | +0.0000 [-0.0759, +0.0759] | -0.0419 [-0.0538, -0.0305] |

## 2A. Identifiability and its limits

At site i let the two vectors be \(a_i,b_i\), their sum \(S_i\), and their difference \(D_i\). For each projection row w, expansion of the measured sum of squares gives

\[
2Q_i-(w^T S_i)^2=(w^T D_i)^2.
\]

For a shared edge projection w at both endpoints, expansion of the sum of user-specific edge products gives

\[
2C_{ij}-(w^T S_i)(w^T S_j)=(w^T D_i)(w^T D_j).
\]

**The first identity needs a phase retrieval condition to imply just one unknown sign per vector.** For example, with \(W=I\), both \((1,2)\) and \((1,-2)\) have squares \((1,4)\) and are unrelated by a single sign. For any invertible square W and generic D, flipping each projected coordinate separately gives \(2^d\) possibilities before using edges or priors. This applies to interpreting the benchmark's ten local projections. Its learned receiver has no general exact-recovery guarantee.

The constructive synthetic example uses d = 4 and 16 unit rows. These are the four coordinate axes and both \((e_r\pm e_c)/\sqrt{2}\) for every r < c. This uses 4 + 16 + 4 real slots per site with boundary padding. The axis measurements give the diagonal of \(D_iD_i^T\). Half the difference between the two signed-pair measurements gives each off-diagonal entry. The leading eigenvector scaled by the square root of the nonnegative leading eigenvalue recovers a representative \(v_i=\pm D_i\) in the noiseless case.

Write \(D_i=t_i v_i\). Dividing each edge identity by \((w^T v_i)(w^T v_j)\) determines \(t_i t_j\) whenever both factors are nonzero. A spanning tree determines every sign given its root. Consequently the 256 independent site choices give \(2^{256}\) labelings before edges and exactly two on a connected informative graph. They exchange the same two entire fields via \((S_i\pm D_i)/2\). Cutting all edges across the central vertical boundary leaves two components and four choices. Zero projections can also disconnect the informative graph.

The experiment uses 32 independent pairs of 16×16 fields with iid standard Gaussian coordinates, 930 valid right, down and diagonal edges, and w equal to the first axis on every edge. Gaussian noise with standard deviation \(10^{-s/20}\) is added independently to each raw sum, square sum and edge sum. The same standardized draws are reused across s. These are raw feature noise levels without power normalization. Adding the projected noise variance corrects the squared-sum bias. We use the top eigenvector signs of the symmetric signed adjacency normalized by absolute weighted degrees. An edge weight equals its measured difference product times the two projected representatives. Truth enters only in scoring. Near-zero anchor projections make some edges unreliable.

The worst noiseless identity errors were 1.42e-14 for the squares and 3.64e-15 for edges. Every trial aligned globally. The table reports trial means. Local RMSE permits a sign per site. Pair RMSE permits one global swap.

| Noise level, dB | Local Δ RMSE | Wrong edge sign | Wrong site | Pair RMSE | All sites correct |
| --- | --- | --- | --- | --- | --- |
| noiseless | 5.2049e-16 | 0 | 0 | 2.6025e-16 | 1 |
| 0 | 0.89394 | 0.40302 | 0.42078 | 1.1098 | 0 |
| 5 | 0.57643 | 0.33222 | 0.28235 | 0.79269 | 0 |
| 10 | 0.35175 | 0.25245 | 0.11292 | 0.44066 | 0 |
| 15 | 0.20429 | 0.17923 | 0.06604 | 0.30535 | 0 |
| 20 | 0.11606 | 0.11888 | 0.036743 | 0.21885 | 0 |
| 40 | 0.011791 | 0.021505 | 0.0041504 | 0.052576 | 0.25 |

### Checking the actual 10 + 10 + 4 projection layout

For the learned W and directional row v, a separate test uses one independent 10-dimensional Gaussian field pair with raw ideal moments and no per-user branch normalization. Invert W after assigning signs to the ten projected magnitudes. Fixing the first projected sign positive leaves 512 representatives per vertex. The absolute edge product selects two endpoint representatives by searching the 512 × 512 possible products. The signed edge then fixes their relative orientation. We check agreement across all incident edges and propagate from a single root.

For invertible W with every coordinate of \(v^T W^{-1}\) nonzero, two inequivalent candidate pairs yield different bilinear polynomials in the two vectors of projected magnitudes, even after allowing an overall sign. Their equality is a measure-zero event under a joint continuous density. This generic argument uses the edge magnitudes as well as their signs. It assumes exact observations and says nothing about numerical stability.

The learned square matrix had condition number 3.504. The smallest absolute directional mixing coefficient was 0.00808. All 930 noiseless edges selected the correct representatives at both ends, with worst absolute global difference error 7.82e-14. The closest runner-up product missed by just 3.91e-09. At raw 20 dB the fraction of edges independently selecting both exact sign patterns fell to 0.00%. This is a stringent discrete test of a single-edge search. The neural receiver below processes the full noisy grid jointly and never enumerates these candidates.

## 2B. Visual experiment

### Data and calibration

The training population uses the first 4,000 sorted-file indices after the shared seed-42 COCO train2017 shuffle. The cache stores the scaled posterior means from the frozen SD1.5 VAE on 256×256 RGB crops. A 2×2 pixel unshuffle maps 4×32×32 latents into 16×16 sites with 16 coordinates. Each coordinate uses its own training population mean and standard deviation. The held-out COCO validation shuffle uses its first 200 images for random consecutive pairs. The next 1,000 form a disjoint candidate pool. We repeatedly take the largest DINOv2 cosine among unused pairs and remove both endpoints. This hard split is deliberately selected on the same feature family used for evaluation. Its semantic scores reflect selection as well as reconstruction. Kodak24 center crops and ImageNet300 test indices 150–299 use consecutive pairs. All source images differ within pairs.

The following calibration decodes the original VAE latents without a channel. It measures the loss in the image representation alone. Reference embeddings recomputed from cached RGB images had minimum cosine above 0.9999 against the cached features.

| Dataset | Pairs | Mean source cosine | VAE PSNR | VAE DINO | VAE pair ID |
| --- | --- | --- | --- | --- | --- |
| COCO-Random100Pairs | 100 | 0.0257 | 24.3181 | 0.9274 | 1.0000 |
| COCO-HardSemantic50Pairs | 50 | 0.8606 | 23.3667 | 0.9619 | 1.0000 |
| Kodak24-12Pairs | 12 | 0.1287 | 25.1268 | 0.9506 | 1.0000 |
| ImageNet-75Pairs | 75 | 0.0171 | 24.6371 | 0.9451 | 1.0000 |

### Channel, energy and architecture

Each MAC uses the same encoder instance independently on both inputs without identity, gain or partner information. The receiver sees the noisy weighted sum, noise level and sorted gains. A0–A20 use two unit gains. R10 draws independent positive amplitudes per pair with squared amplitudes exponential of mean one. Every model uses exactly the same pair order, noise realization and gains within a condition. Noise variance per real component is \(10^{-s/10}\). Equal gains provide no received-power ordering for conventional power-domain cancellation. We did not measure a separate SIC method.

The physical budget is 256 × 24 = 6,144 real uses. This is 3,072 complex uses per 196,608 RGB scalars, or complex CBR 1/64. Counting individual real uses gives 1/32. Each simultaneous user has symbol power one. Orthogonal slots give each TDMA user 3,072 real uses and symbol power two. Both users thus spend 6,144 energy units each in all methods, prior to fading. TDMA assumes an orthogonal schedule and a known gain for each slot.

The largest absolute energy error over all evaluation transmissions was 0.0014648 units. Every encoder uses an input linear map, a width-128 ConvNeXt block with a depthwise 5×5 convolution and 4× MLP, layer normalization and an output projection. The width-320 receiver uses a linear stem, fixed two-axis sinusoidal positions, a ConvNeXt block and two five-head global self-attention blocks with 3× MLPs. A shared trunk produces two 16-dimensional output slots jointly for simultaneous users. TDMA reuses one 16-dimensional decoder on both orthogonal slots.

| Key | Architecture | Transmitter | Trainable | Total | Last 250 L1 PIT |
| --- | --- | --- | --- | --- | --- |
| Full | MomentMAC_Full | 10 linear + 10 learned squares + 4 learned products | 3051190 | 3051190 | 0.87619 |
| PIT | Unstructured_PIT_MAC | 24 unrestricted | 3047736 | 3047736 | 0.83550 |
| Local | LocalQuad_MAC | 12 linear + 12 learned squares | 3051452 | 3051452 | 0.84276 |
| Random | RandomMoment_MAC | 10 linear + 10 fixed squares + 4 fixed products | 3051050 | 3051190 | 0.89291 |
| TDMA | EqualEnergy_TDMA | 12 unrestricted per slot | 3035932 | 3035932 | 0.46195 |

For Random the compact encoder remains trainable. Its square projection matrix and four directional projections are frozen orthonormal rows within their respective frames. Full learns both sets of unit rows. Edges use right, down, down-right and down-left neighbors with zero for missing endpoints. The compact features have unit RMS per image. Squared projections are centered by one and the quadratic and edge branches each use their own per-image RMS before final codeword normalization. This gives each branch equal average power per coordinate. Local uses the analogous two branches.

With \(H=h_A+h_B\), let U denote the linear channel observation, and Y and E the quadratic and edge observations. The receiver concatenates raw observations and algebraic features. For square row w and edge row v these features are

\[
H\bar r_QY_i + H^2 - (w^T U_i)^2 + \sigma^2,
\qquad H\bar r_EE_{ij} - (v^T U_i)(v^T U_j).
\]

With known common scales and no noise they give \(h_A h_B\) times the respective projected squared difference and difference product. The actual receiver only knows training moving averages of the branch RMS values (update coefficient 0.02). No per-user normalization metadata is transmitted. The formulas therefore supply approximate evidence. The local square features include a unit-projection noise bias correction. All three structured variants receive their available algebraic features.

### Training and evaluation

Each final checkpoint follows 4,500 AdamW steps with 64 distinct-within-pair samples per batch, bf16 autocast, weight decay 0.01, gradient norm clipping at 1 and a warmup/cosine schedule with nominal peak 0.0004. Six eager updates precede CUDA graph replay. SNR is uniform in dB from 0 to 20. Each training pair has probability 0.8 of equal gains and 0.2 of independent Rayleigh gains to train the receiver on both regimes. The loss takes the minimum over the two global assignments of the sum of per-source mean absolute standardized latent errors. No patchwise loss or ground truth identity is provided to the receiver.

We undo standardization and pixel unshuffle, decode through the same frozen VAE, then choose the single global permutation minimizing summed RGB squared error. The shared ImageEvaluator computes PSNR, SSIM, MS-SSIM, LPIPS-Alex and DINOv2 cosine under that assignment. Each metric averages both images, then pairs. Pair ID requires **both** outputs to prefer their assigned source over the other under DINO cosine. The JSON also reports per-output accuracy, mean matched-minus-other cosine, output similarity, and the fraction of pairs for which both outputs prefer one source. Ties do not count as successful identifications.

For each domain separately, pooled MSE averages both outputs over all sites and channels before the logarithm. We compare the best global assignment to the best joint two-output assignment at each of 256 sites. A site comprises one 16-dimensional standardized token or a 16×16 RGB patch. The PSNR peak is one in both domains, a reference unit in standardized latent space. The peak cancels in BindingGap, equal to \(10\log_{10}(\text{MSE}_{global}/\text{MSE}_{oracle})\). PatchSwapRate counts sites strictly favoring the opposite assignment. The diagnostic global pixel PSNR differs from the usual average of per-image PSNRs because of the order of the logarithm and averaging. A small gap alone cannot establish disentanglement. Identical outputs give a zero gap, as does perfect separation. Texture errors and weak source contrast also affect local assignments.

Paired intervals use the shared paired_bootstrap_ci with 3,000 percentile resamples of entire collisions and seed 42. This retains dependence between the two reconstructions. Intervals are pointwise, without multiplicity adjustment. The runs use one training seed and one channel draw per pair per condition. They quantify variation across the observed pairs, with no estimate of training-seed variability. Kodak has only 12 pairs. The pooled bootstrap samples all pairs together. The JSON includes pair identifiers, channel draws for fading, training statistics, diagnostic global and oracle PSNRs and Full-minus-baseline intervals for every reported score.

## Scores by condition

PSNR and gaps are in dB. P denotes pixels and Z standardized latent tokens. Swap and Pair ID are fractions. Smaller LPIPS, gaps and swap rates are preferred, subject to the collapse caveat. The other scores increase with quality.

### Pooled-237Pairs

| Channel | Model | PSNR | SSIM | MS-SSIM | LPIPS | DINO | Pair ID | Gap P | Swap P | Gap Z | Swap Z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Full | 16.0176 | 0.3889 | 0.4821 | 0.6925 | 0.0396 | 0.3165 | 0.4039 | 0.1576 | 0.2224 | 0.1516 |
| A0 | PIT | 16.0003 | 0.3929 | 0.5243 | 0.5873 | 0.0938 | 0.4473 | 0.7074 | 0.1906 | 0.3937 | 0.1740 |
| A0 | Local | 15.8997 | 0.3873 | 0.4848 | 0.6737 | 0.0458 | 0.2911 | 0.5011 | 0.1678 | 0.2436 | 0.1572 |
| A0 | Random | 15.9341 | 0.3874 | 0.4759 | 0.7084 | 0.0346 | 0.2996 | 0.4271 | 0.1652 | 0.2465 | 0.1615 |
| A0 | TDMA | 18.4154 | 0.4656 | 0.6488 | 0.4012 | 0.2405 | 0.8397 | 0.0119 | 0.0115 | 0.0000 | 0.0001 |
| A5 | Full | 17.0978 | 0.4123 | 0.5612 | 0.5884 | 0.0855 | 0.4430 | 0.3475 | 0.1129 | 0.2674 | 0.1152 |
| A5 | PIT | 16.8427 | 0.4247 | 0.6016 | 0.4779 | 0.2214 | 0.7089 | 0.7761 | 0.1606 | 0.5416 | 0.1528 |
| A5 | Local | 16.9549 | 0.4127 | 0.5647 | 0.5615 | 0.1065 | 0.4895 | 0.4464 | 0.1253 | 0.2934 | 0.1222 |
| A5 | Random | 16.9567 | 0.4090 | 0.5520 | 0.6025 | 0.0774 | 0.4262 | 0.3888 | 0.1218 | 0.2973 | 0.1249 |
| A5 | TDMA | 19.8115 | 0.5186 | 0.7357 | 0.2767 | 0.5191 | 0.9536 | 0.0017 | 0.0019 | 0.0000 | 0.0000 |
| A10 | Full | 17.6453 | 0.4297 | 0.6045 | 0.5213 | 0.1409 | 0.6118 | 0.4076 | 0.0908 | 0.3422 | 0.0965 |
| A10 | PIT | 17.3065 | 0.4478 | 0.6463 | 0.4194 | 0.3281 | 0.7342 | 0.8204 | 0.1414 | 0.6395 | 0.1386 |
| A10 | Local | 17.5921 | 0.4349 | 0.6154 | 0.4816 | 0.1792 | 0.6793 | 0.4619 | 0.1018 | 0.3679 | 0.1010 |
| A10 | Random | 17.4817 | 0.4238 | 0.5949 | 0.5368 | 0.1282 | 0.5781 | 0.3979 | 0.1028 | 0.3518 | 0.1072 |
| A10 | TDMA | 20.6090 | 0.5517 | 0.7796 | 0.2184 | 0.6663 | 0.9873 | 0.0003 | 0.0004 | 0.0000 | 0.0000 |
| A15 | Full | 17.9137 | 0.4392 | 0.6281 | 0.4905 | 0.1742 | 0.7004 | 0.4127 | 0.0863 | 0.3922 | 0.0895 |
| A15 | PIT | 17.5118 | 0.4599 | 0.6652 | 0.3934 | 0.3760 | 0.7890 | 0.8567 | 0.1374 | 0.7141 | 0.1366 |
| A15 | Local | 17.9362 | 0.4478 | 0.6437 | 0.4413 | 0.2432 | 0.7173 | 0.4673 | 0.0876 | 0.4296 | 0.0886 |
| A15 | Random | 17.7539 | 0.4328 | 0.6183 | 0.5048 | 0.1606 | 0.6835 | 0.4086 | 0.0953 | 0.3933 | 0.0988 |
| A15 | TDMA | 20.9611 | 0.5666 | 0.7965 | 0.1969 | 0.7206 | 1.0000 | 0.0003 | 0.0002 | 0.0000 | 0.0000 |
| A20 | Full | 18.0196 | 0.4433 | 0.6387 | 0.4759 | 0.1939 | 0.7046 | 0.4006 | 0.0829 | 0.4053 | 0.0884 |
| A20 | PIT | 17.5706 | 0.4642 | 0.6724 | 0.3827 | 0.4022 | 0.7722 | 0.8956 | 0.1370 | 0.7578 | 0.1368 |
| A20 | Local | 18.0619 | 0.4540 | 0.6555 | 0.4224 | 0.2790 | 0.7932 | 0.4744 | 0.0834 | 0.4714 | 0.0868 |
| A20 | Random | 17.8709 | 0.4379 | 0.6294 | 0.4897 | 0.1803 | 0.6793 | 0.4058 | 0.0890 | 0.3973 | 0.0928 |
| A20 | TDMA | 21.0862 | 0.5723 | 0.8029 | 0.1886 | 0.7381 | 1.0000 | 0.0003 | 0.0002 | 0.0000 | 0.0000 |
| R10 | Full | 16.8507 | 0.4131 | 0.5532 | 0.5914 | 0.1152 | 0.5105 | 0.4188 | 0.1186 | 0.2998 | 0.0989 |
| R10 | PIT | 17.1957 | 0.4476 | 0.6055 | 0.4785 | 0.3229 | 0.5190 | 0.5301 | 0.1262 | 0.3354 | 0.0991 |
| R10 | Local | 16.8442 | 0.4179 | 0.5626 | 0.5570 | 0.1570 | 0.5105 | 0.4373 | 0.1157 | 0.3084 | 0.0953 |
| R10 | Random | 16.6725 | 0.4085 | 0.5430 | 0.6015 | 0.1086 | 0.4852 | 0.4717 | 0.1286 | 0.3138 | 0.1058 |
| R10 | TDMA | 19.8332 | 0.5206 | 0.7289 | 0.2889 | 0.5392 | 0.9283 | 0.0083 | 0.0062 | 0.0001 | 0.0002 |

### COCO-Random100Pairs

| Channel | Model | PSNR | SSIM | MS-SSIM | LPIPS | DINO | Pair ID | Gap P | Swap P | Gap Z | Swap Z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Full | 15.9457 | 0.3959 | 0.4868 | 0.6879 | 0.0561 | 0.3500 | 0.2795 | 0.1260 | 0.1680 | 0.1244 |
| A0 | PIT | 15.8645 | 0.4017 | 0.5331 | 0.5848 | 0.0882 | 0.5300 | 0.6332 | 0.1696 | 0.3413 | 0.1497 |
| A0 | Local | 15.6291 | 0.3924 | 0.4849 | 0.6721 | 0.0569 | 0.3100 | 0.4866 | 0.1547 | 0.2240 | 0.1398 |
| A0 | Random | 15.8681 | 0.3943 | 0.4794 | 0.7037 | 0.0504 | 0.3600 | 0.2755 | 0.1295 | 0.1826 | 0.1291 |
| A0 | TDMA | 18.1605 | 0.4748 | 0.6562 | 0.3981 | 0.2308 | 0.8600 | 0.0110 | 0.0091 | 0.0000 | 0.0001 |
| A5 | Full | 17.1174 | 0.4221 | 0.5722 | 0.5765 | 0.0991 | 0.5500 | 0.2174 | 0.0781 | 0.1784 | 0.0840 |
| A5 | PIT | 16.8582 | 0.4378 | 0.6161 | 0.4675 | 0.2042 | 0.7900 | 0.6068 | 0.1276 | 0.4280 | 0.1284 |
| A5 | Local | 16.7407 | 0.4205 | 0.5700 | 0.5533 | 0.1198 | 0.5800 | 0.4556 | 0.1164 | 0.3022 | 0.1082 |
| A5 | Random | 16.9231 | 0.4173 | 0.5604 | 0.5940 | 0.0934 | 0.5200 | 0.2451 | 0.0955 | 0.2248 | 0.0983 |
| A5 | TDMA | 19.6232 | 0.5327 | 0.7455 | 0.2721 | 0.4942 | 1.0000 | 0.0012 | 0.0014 | 0.0000 | 0.0000 |
| A10 | Full | 17.7749 | 0.4422 | 0.6240 | 0.5046 | 0.1490 | 0.6900 | 0.2015 | 0.0552 | 0.2203 | 0.0630 |
| A10 | PIT | 17.3404 | 0.4617 | 0.6614 | 0.4085 | 0.2938 | 0.8700 | 0.7080 | 0.1119 | 0.5430 | 0.1127 |
| A10 | Local | 17.4623 | 0.4461 | 0.6256 | 0.4670 | 0.1864 | 0.7500 | 0.4508 | 0.0879 | 0.3424 | 0.0843 |
| A10 | Random | 17.5288 | 0.4349 | 0.6087 | 0.5246 | 0.1360 | 0.6200 | 0.2243 | 0.0711 | 0.2318 | 0.0773 |
| A10 | TDMA | 20.4300 | 0.5677 | 0.7902 | 0.2137 | 0.6240 | 1.0000 | 0.0002 | 0.0004 | 0.0000 | 0.0000 |
| A15 | Full | 18.0864 | 0.4529 | 0.6484 | 0.4707 | 0.1746 | 0.8100 | 0.2031 | 0.0478 | 0.2462 | 0.0576 |
| A15 | PIT | 17.5408 | 0.4757 | 0.6801 | 0.3820 | 0.3386 | 0.8800 | 0.7442 | 0.1127 | 0.6099 | 0.1111 |
| A15 | Local | 17.8205 | 0.4600 | 0.6534 | 0.4258 | 0.2410 | 0.7700 | 0.4432 | 0.0791 | 0.4043 | 0.0762 |
| A15 | Random | 17.8375 | 0.4447 | 0.6343 | 0.4895 | 0.1647 | 0.8200 | 0.2278 | 0.0666 | 0.2609 | 0.0727 |
| A15 | TDMA | 20.7941 | 0.5837 | 0.8065 | 0.1928 | 0.6790 | 1.0000 | 0.0000 | 0.0001 | 0.0000 | 0.0000 |
| A20 | Full | 18.2201 | 0.4580 | 0.6598 | 0.4555 | 0.1985 | 0.8100 | 0.1848 | 0.0445 | 0.2428 | 0.0530 |
| A20 | PIT | 17.6365 | 0.4807 | 0.6886 | 0.3705 | 0.3608 | 0.8900 | 0.7584 | 0.1100 | 0.6236 | 0.1107 |
| A20 | Local | 17.9565 | 0.4674 | 0.6663 | 0.4066 | 0.2716 | 0.8300 | 0.4639 | 0.0724 | 0.4514 | 0.0741 |
| A20 | Random | 17.9326 | 0.4499 | 0.6441 | 0.4749 | 0.1834 | 0.7700 | 0.2503 | 0.0636 | 0.2867 | 0.0698 |
| A20 | TDMA | 20.9211 | 0.5894 | 0.8126 | 0.1852 | 0.6982 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R10 | Full | 16.7237 | 0.4207 | 0.5589 | 0.5832 | 0.1288 | 0.5400 | 0.3229 | 0.0972 | 0.2342 | 0.0820 |
| R10 | PIT | 17.0914 | 0.4575 | 0.6073 | 0.4755 | 0.3060 | 0.5500 | 0.4873 | 0.1101 | 0.3144 | 0.0897 |
| R10 | Local | 16.6444 | 0.4247 | 0.5670 | 0.5483 | 0.1626 | 0.5600 | 0.4035 | 0.1040 | 0.2733 | 0.0858 |
| R10 | Random | 16.6805 | 0.4191 | 0.5535 | 0.5891 | 0.1221 | 0.5700 | 0.3112 | 0.0961 | 0.1906 | 0.0819 |
| R10 | TDMA | 19.5832 | 0.5335 | 0.7343 | 0.2893 | 0.5062 | 0.9300 | 0.0064 | 0.0046 | 0.0001 | 0.0001 |

### COCO-HardSemantic50Pairs

| Channel | Model | PSNR | SSIM | MS-SSIM | LPIPS | DINO | Pair ID | Gap P | Swap P | Gap Z | Swap Z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Full | 15.5661 | 0.3591 | 0.4512 | 0.7327 | 0.0206 | 0.2400 | 0.5215 | 0.2511 | 0.2758 | 0.2357 |
| A0 | PIT | 15.6223 | 0.3609 | 0.4962 | 0.6201 | 0.1181 | 0.3000 | 0.7442 | 0.2742 | 0.4077 | 0.2744 |
| A0 | Local | 15.5596 | 0.3582 | 0.4540 | 0.7101 | 0.0312 | 0.2000 | 0.5790 | 0.2423 | 0.3324 | 0.2556 |
| A0 | Random | 15.4483 | 0.3593 | 0.4458 | 0.7479 | 0.0147 | 0.2400 | 0.5657 | 0.2671 | 0.3177 | 0.2595 |
| A0 | TDMA | 18.0624 | 0.4366 | 0.6348 | 0.4126 | 0.2404 | 0.7400 | 0.0177 | 0.0196 | 0.0001 | 0.0002 |
| A5 | Full | 16.3995 | 0.3759 | 0.5216 | 0.6382 | 0.0540 | 0.2200 | 0.4182 | 0.1884 | 0.3648 | 0.1951 |
| A5 | PIT | 16.0866 | 0.3828 | 0.5561 | 0.5234 | 0.2599 | 0.4200 | 0.9526 | 0.2764 | 0.6961 | 0.2545 |
| A5 | Local | 16.2785 | 0.3777 | 0.5212 | 0.6066 | 0.0843 | 0.3200 | 0.5367 | 0.1920 | 0.3849 | 0.1945 |
| A5 | Random | 16.2419 | 0.3768 | 0.5133 | 0.6477 | 0.0457 | 0.2200 | 0.5548 | 0.2030 | 0.3933 | 0.2042 |
| A5 | TDMA | 19.3249 | 0.4888 | 0.7232 | 0.2844 | 0.5466 | 0.8000 | 0.0033 | 0.0039 | 0.0000 | 0.0000 |
| A10 | Full | 16.7502 | 0.3891 | 0.5571 | 0.5756 | 0.1059 | 0.4000 | 0.5992 | 0.1691 | 0.5048 | 0.1767 |
| A10 | PIT | 16.5768 | 0.4056 | 0.5988 | 0.4640 | 0.3810 | 0.3800 | 0.8766 | 0.2380 | 0.7169 | 0.2209 |
| A10 | Local | 16.7405 | 0.3945 | 0.5673 | 0.5317 | 0.1411 | 0.4400 | 0.5707 | 0.1721 | 0.5068 | 0.1701 |
| A10 | Random | 16.5349 | 0.3841 | 0.5444 | 0.5898 | 0.0898 | 0.3600 | 0.6779 | 0.1973 | 0.5747 | 0.1974 |
| A10 | TDMA | 20.0495 | 0.5222 | 0.7676 | 0.2243 | 0.7271 | 0.9400 | 0.0005 | 0.0005 | 0.0000 | 0.0000 |
| A15 | Full | 16.7939 | 0.3939 | 0.5727 | 0.5509 | 0.1387 | 0.4200 | 0.7375 | 0.1759 | 0.6705 | 0.1728 |
| A15 | PIT | 16.6918 | 0.4147 | 0.6161 | 0.4375 | 0.4418 | 0.5600 | 0.9813 | 0.2291 | 0.8541 | 0.2145 |
| A15 | Local | 17.0305 | 0.4058 | 0.5905 | 0.4943 | 0.1965 | 0.5400 | 0.6237 | 0.1523 | 0.5743 | 0.1563 |
| A15 | Random | 16.7834 | 0.3923 | 0.5655 | 0.5616 | 0.1194 | 0.4000 | 0.6805 | 0.1816 | 0.6161 | 0.1762 |
| A15 | TDMA | 20.3772 | 0.5373 | 0.7860 | 0.2021 | 0.7859 | 1.0000 | 0.0006 | 0.0003 | 0.0000 | 0.0000 |
| A20 | Full | 16.8764 | 0.3966 | 0.5821 | 0.5368 | 0.1522 | 0.4200 | 0.7359 | 0.1729 | 0.6882 | 0.1760 |
| A20 | PIT | 16.6658 | 0.4179 | 0.6205 | 0.4283 | 0.4654 | 0.5000 | 1.0813 | 0.2321 | 0.9538 | 0.2188 |
| A20 | Local | 17.1748 | 0.4104 | 0.6031 | 0.4755 | 0.2353 | 0.6800 | 0.5811 | 0.1444 | 0.6063 | 0.1493 |
| A20 | Random | 16.8838 | 0.3955 | 0.5765 | 0.5470 | 0.1366 | 0.4800 | 0.6745 | 0.1723 | 0.6278 | 0.1704 |
| A20 | TDMA | 20.4978 | 0.5432 | 0.7925 | 0.1932 | 0.8067 | 1.0000 | 0.0006 | 0.0003 | 0.0000 | 0.0000 |
| R10 | Full | 16.1586 | 0.3798 | 0.5132 | 0.6400 | 0.0854 | 0.3400 | 0.5551 | 0.1991 | 0.3770 | 0.1566 |
| R10 | PIT | 16.4889 | 0.4173 | 0.5755 | 0.5177 | 0.3371 | 0.3800 | 0.5946 | 0.1999 | 0.3807 | 0.1562 |
| R10 | Local | 16.2168 | 0.3848 | 0.5223 | 0.6030 | 0.1248 | 0.2000 | 0.5587 | 0.1762 | 0.4130 | 0.1502 |
| R10 | Random | 15.8951 | 0.3709 | 0.4973 | 0.6538 | 0.0800 | 0.2600 | 0.7415 | 0.2241 | 0.5023 | 0.1789 |
| R10 | TDMA | 19.3053 | 0.4894 | 0.7133 | 0.2989 | 0.5700 | 0.8600 | 0.0078 | 0.0066 | 0.0004 | 0.0005 |

### Kodak24-12Pairs

| Channel | Model | PSNR | SSIM | MS-SSIM | LPIPS | DINO | Pair ID | Gap P | Swap P | Gap Z | Swap Z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Full | 17.3330 | 0.4026 | 0.4929 | 0.7232 | 0.0406 | 0.1667 | 0.4052 | 0.1621 | 0.1937 | 0.1595 |
| A0 | PIT | 16.8884 | 0.3939 | 0.5313 | 0.6027 | 0.1348 | 0.5000 | 0.7293 | 0.2100 | 0.4929 | 0.1888 |
| A0 | Local | 16.7500 | 0.3916 | 0.4799 | 0.7249 | 0.0476 | 0.2500 | 0.8302 | 0.2432 | 0.3886 | 0.1849 |
| A0 | Random | 17.2664 | 0.4022 | 0.4889 | 0.7411 | 0.0388 | 0.3333 | 0.4729 | 0.1693 | 0.3097 | 0.1644 |
| A0 | TDMA | 19.3190 | 0.4601 | 0.6328 | 0.4101 | 0.2866 | 0.8333 | 0.0117 | 0.0143 | 0.0001 | 0.0003 |
| A5 | Full | 17.8311 | 0.4145 | 0.5480 | 0.6272 | 0.1158 | 0.5000 | 0.7316 | 0.1615 | 0.4511 | 0.1536 |
| A5 | PIT | 17.8320 | 0.4168 | 0.6058 | 0.4858 | 0.2473 | 0.8333 | 0.6693 | 0.1579 | 0.5713 | 0.1621 |
| A5 | Local | 17.9500 | 0.4080 | 0.5469 | 0.6118 | 0.1387 | 0.4167 | 0.4516 | 0.1660 | 0.3919 | 0.1927 |
| A5 | Random | 18.3098 | 0.4195 | 0.5651 | 0.6150 | 0.1185 | 0.6667 | 0.3370 | 0.1097 | 0.3102 | 0.1165 |
| A5 | TDMA | 20.7676 | 0.5102 | 0.7212 | 0.2801 | 0.5293 | 1.0000 | 0.0012 | 0.0016 | 0.0000 | 0.0000 |
| A10 | Full | 18.3664 | 0.4300 | 0.5925 | 0.5420 | 0.1907 | 0.5833 | 0.4431 | 0.1097 | 0.3580 | 0.1113 |
| A10 | PIT | 18.2998 | 0.4365 | 0.6495 | 0.4247 | 0.3251 | 0.7500 | 0.6782 | 0.1423 | 0.7666 | 0.1579 |
| A10 | Local | 18.3530 | 0.4226 | 0.5852 | 0.5427 | 0.1953 | 0.5833 | 0.5491 | 0.1631 | 0.5488 | 0.1670 |
| A10 | Random | 18.8059 | 0.4295 | 0.6062 | 0.5403 | 0.2007 | 0.7500 | 0.2650 | 0.0700 | 0.3268 | 0.0882 |
| A10 | TDMA | 21.4921 | 0.5400 | 0.7643 | 0.2227 | 0.6987 | 1.0000 | 0.0001 | 0.0007 | 0.0000 | 0.0000 |
| A15 | Full | 18.7207 | 0.4367 | 0.6172 | 0.5100 | 0.2475 | 0.5833 | 0.3677 | 0.1113 | 0.3866 | 0.1042 |
| A15 | PIT | 18.4758 | 0.4467 | 0.6713 | 0.4011 | 0.3852 | 0.7500 | 0.6865 | 0.1406 | 0.8155 | 0.1559 |
| A15 | Local | 18.3991 | 0.4311 | 0.6154 | 0.5032 | 0.2271 | 0.5000 | 0.8936 | 0.1227 | 0.9409 | 0.1312 |
| A15 | Random | 18.9540 | 0.4346 | 0.6281 | 0.5049 | 0.2670 | 0.8333 | 0.2764 | 0.0706 | 0.3692 | 0.0827 |
| A15 | TDMA | 21.8494 | 0.5540 | 0.7841 | 0.1975 | 0.7445 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A20 | Full | 18.8520 | 0.4428 | 0.6311 | 0.4911 | 0.2690 | 0.7500 | 0.3949 | 0.0957 | 0.3958 | 0.1006 |
| A20 | PIT | 18.5262 | 0.4506 | 0.6768 | 0.3894 | 0.3929 | 0.7500 | 0.7436 | 0.1497 | 0.8845 | 0.1540 |
| A20 | Local | 18.4233 | 0.4346 | 0.6211 | 0.4879 | 0.2783 | 0.5000 | 0.9310 | 0.1413 | 0.9977 | 0.1468 |
| A20 | Random | 19.1296 | 0.4410 | 0.6404 | 0.4905 | 0.2691 | 0.7500 | 0.2692 | 0.0635 | 0.3552 | 0.0726 |
| A20 | TDMA | 21.9746 | 0.5601 | 0.7913 | 0.1897 | 0.7675 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R10 | Full | 18.2921 | 0.4273 | 0.5593 | 0.6219 | 0.1007 | 0.4167 | 0.2336 | 0.0898 | 0.2106 | 0.0693 |
| R10 | PIT | 18.4184 | 0.4494 | 0.6104 | 0.4906 | 0.3012 | 0.5833 | 0.2579 | 0.1113 | 0.2290 | 0.0947 |
| R10 | Local | 18.0709 | 0.4243 | 0.5609 | 0.6149 | 0.1746 | 0.5833 | 0.3702 | 0.1165 | 0.2843 | 0.0889 |
| R10 | Random | 17.7737 | 0.4163 | 0.5326 | 0.6319 | 0.0963 | 0.3333 | 0.4411 | 0.0876 | 0.2836 | 0.0755 |
| R10 | TDMA | 20.5021 | 0.5017 | 0.7008 | 0.3251 | 0.5088 | 0.8333 | 0.0200 | 0.0153 | 0.0001 | 0.0003 |

### ImageNet-75Pairs

| Channel | Model | PSNR | SSIM | MS-SSIM | LPIPS | DINO | Pair ID | Gap P | Swap P | Gap Z | Swap Z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Full | 16.2040 | 0.3972 | 0.4947 | 0.6670 | 0.0303 | 0.3467 | 0.4912 | 0.1366 | 0.2640 | 0.1306 |
| A0 | PIT | 16.2914 | 0.4024 | 0.5300 | 0.5663 | 0.0785 | 0.4267 | 0.7784 | 0.1598 | 0.4384 | 0.1370 |
| A0 | Local | 16.3512 | 0.3991 | 0.5059 | 0.6433 | 0.0404 | 0.3333 | 0.4158 | 0.1235 | 0.1873 | 0.1103 |
| A0 | Random | 16.1327 | 0.3944 | 0.4893 | 0.6831 | 0.0261 | 0.2533 | 0.5297 | 0.1443 | 0.2743 | 0.1389 |
| A0 | TDMA | 18.8462 | 0.4735 | 0.6509 | 0.3964 | 0.2461 | 0.8800 | 0.0092 | 0.0087 | 0.0000 | 0.0001 |
| A5 | Full | 17.4198 | 0.4230 | 0.5751 | 0.5647 | 0.0836 | 0.4400 | 0.4125 | 0.1011 | 0.2919 | 0.0973 |
| A5 | PIT | 17.1678 | 0.4362 | 0.6119 | 0.4603 | 0.2146 | 0.7733 | 0.9013 | 0.1280 | 0.5854 | 0.1160 |
| A5 | Local | 17.5321 | 0.4265 | 0.5894 | 0.5342 | 0.0985 | 0.4933 | 0.3730 | 0.0862 | 0.2049 | 0.0815 |
| A5 | Random | 17.2617 | 0.4178 | 0.5646 | 0.5816 | 0.0706 | 0.4000 | 0.4779 | 0.1047 | 0.3277 | 0.1087 |
| A5 | TDMA | 20.2340 | 0.5210 | 0.7333 | 0.2772 | 0.5324 | 0.9867 | 0.0012 | 0.0014 | 0.0000 | 0.0000 |
| A10 | Full | 17.9537 | 0.4400 | 0.6122 | 0.5040 | 0.1455 | 0.6533 | 0.5490 | 0.0828 | 0.3938 | 0.0853 |
| A10 | PIT | 17.5889 | 0.4591 | 0.6574 | 0.4033 | 0.3391 | 0.7867 | 0.9554 | 0.1161 | 0.6963 | 0.1151 |
| A10 | Local | 18.2110 | 0.4488 | 0.6386 | 0.4578 | 0.1924 | 0.7600 | 0.3901 | 0.0635 | 0.2804 | 0.0666 |
| A10 | Random | 17.8384 | 0.4345 | 0.6084 | 0.5171 | 0.1317 | 0.6400 | 0.4641 | 0.0874 | 0.3671 | 0.0900 |
| A10 | TDMA | 21.0793 | 0.5520 | 0.7758 | 0.2200 | 0.6770 | 1.0000 | 0.0004 | 0.0004 | 0.0000 | 0.0000 |
| A15 | Full | 18.3008 | 0.4517 | 0.6398 | 0.4734 | 0.1856 | 0.7600 | 0.4830 | 0.0737 | 0.4024 | 0.0742 |
| A15 | PIT | 17.8654 | 0.4710 | 0.6773 | 0.3782 | 0.3807 | 0.8267 | 0.9510 | 0.1089 | 0.7433 | 0.1155 |
| A15 | Local | 18.6202 | 0.4623 | 0.6708 | 0.4167 | 0.2797 | 0.8000 | 0.3268 | 0.0501 | 0.2850 | 0.0531 |
| A15 | Random | 18.0974 | 0.4436 | 0.6307 | 0.4875 | 0.1656 | 0.6667 | 0.4896 | 0.0800 | 0.4253 | 0.0845 |
| A15 | TDMA | 21.4307 | 0.5655 | 0.7923 | 0.1987 | 0.7287 | 1.0000 | 0.0004 | 0.0003 | 0.0000 | 0.0000 |
| A20 | Full | 18.3811 | 0.4549 | 0.6495 | 0.4599 | 0.2035 | 0.7467 | 0.4658 | 0.0721 | 0.4349 | 0.0752 |
| A20 | PIT | 17.9331 | 0.4754 | 0.6849 | 0.3675 | 0.4167 | 0.8000 | 0.9790 | 0.1076 | 0.7858 | 0.1142 |
| A20 | Local | 18.7360 | 0.4684 | 0.6816 | 0.3977 | 0.3181 | 0.8667 | 0.3441 | 0.0483 | 0.3238 | 0.0524 |
| A20 | Random | 18.2454 | 0.4496 | 0.6432 | 0.4710 | 0.1911 | 0.6800 | 0.4560 | 0.0713 | 0.3980 | 0.0748 |
| A20 | TDMA | 21.5565 | 0.5708 | 0.7986 | 0.1900 | 0.7408 | 1.0000 | 0.0004 | 0.0003 | 0.0000 | 0.0000 |
| R10 | Full | 17.2509 | 0.4230 | 0.5715 | 0.5652 | 0.1191 | 0.6000 | 0.4854 | 0.0980 | 0.3500 | 0.0876 |
| R10 | PIT | 17.6103 | 0.4545 | 0.6222 | 0.4545 | 0.3396 | 0.5600 | 0.5878 | 0.1010 | 0.3501 | 0.0742 |
| R10 | Local | 17.3327 | 0.4297 | 0.5838 | 0.5286 | 0.1683 | 0.6400 | 0.4123 | 0.0908 | 0.2892 | 0.0724 |
| R10 | Random | 17.0040 | 0.4181 | 0.5611 | 0.5783 | 0.1115 | 0.5467 | 0.5107 | 0.1149 | 0.3571 | 0.0939 |
| R10 | TDMA | 20.4113 | 0.5273 | 0.7366 | 0.2758 | 0.5677 | 0.9867 | 0.0091 | 0.0067 | 0.0001 | 0.0001 |

## Reproduction

Run from the Track 2 directory using the existing offline GPU-3 wrapper.

```bash
./run.sh part2a_algebraic_check.py
./run.sh test_momentmac.py
./run.sh run_track2_momentmac.py
```

The driver reuses the first four raw 1,000-image latent shards and the cached test tensors if present, or recreates them through the shared loaders. It standardizes only the requested 4,000 images. The independent training and evaluation implementations are in `fit4k.py` and `measure4k.py`. Final weights are in `checkpoints/` and per-pair scores in `cache/`. With those available, `./run.sh run_track2_momentmac.py --summarize-only` rebuilds the tables. The benchmark does not use the separate training run's weights or its standardization statistics.
