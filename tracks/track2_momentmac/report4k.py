"""Generate all tables from the same unrounded paired statistics as the JSON."""
from pathlib import Path
from collision4k import MODELS
from measure4k import CHANNELS,NAMES

FULL=MODELS[0]
POOL='Pooled-237Pairs'
SHORT=dict(zip(MODELS,['Full','PIT','Local','Random','TDMA']))
CH=dict(zip(CHANNELS,['A0','A5','A10','A15','A20','R10']))
METRICS=['psnr','ssim','ms_ssim','lpips_alex','dinov2_cos','dino_pair_identity_accuracy',
         'pixel_binding_gap_db','pixel_patch_swap_rate','latent_binding_gap_db','latent_patch_swap_rate']
HEAD=['PSNR','SSIM','MS-SSIM','LPIPS','DINO','Pair ID','Gap P','Swap P','Gap Z','Swap Z']


def write_report(obj):
    report=[]
    def add(s):
        report.append(s.strip()+'\n')
    def table(header,rows):
        def line(row):
            return '| '+' | '.join(map(str,row))+' |'
        add('\n'.join([line(header),line(['---']*len(header))]+[line(r) for r in rows]))
    results=obj['results']
    diffs=obj['paired_bootstrap_ci']
    def cmp(name,ch,model,key='psnr'):
        return diffs[name][ch][model][key]
    def interval(c):
        a,b=c['ci95']
        return f"{c['delta']:+.4f} [{a:+.4f}, {b:+.4f}]"
    def regime(name,model,key='psnr',direction=1,credible=False):
        def beats(ch):
            c=cmp(name,ch,model,key)
            threshold=min(direction*x for x in c['ci95']) if credible else direction*c['delta']
            return threshold>0
        return ', '.join(CH[ch] for ch in CH if beats(ch)) or '—'
    def total(model,key='psnr',direction=1,credible=False):
        return sum((min(direction*x for x in cmp(name,ch,model,key)['ci95']) if credible
                    else direction*cmp(name,ch,model,key)['delta'])>0 for name in NAMES for ch in CH)
    add('# MomentMAC under anonymous two-image collisions')
    add('## What the benchmark shows')
    pit,local,random,tdma=MODELS[1:]
    def value(m,ch,k):
        return results[POOL][ch][m][k]
    tdma_wins=sum(results[n][ch][tdma]['psnr']==max(x['psnr'] for x in results[n][ch].values())
                  for n in NAMES for ch in CH)
    add(f"**Equal-energy TDMA achieved the highest mean PSNR in {tdma_wins} of the 24 dataset and channel combinations.** At 10 dB AWGN it reached {value(tdma,'AWGN_10dB','psnr'):.2f} dB across all pairs, compared with {value(FULL,'AWGN_10dB','psnr'):.2f} dB for MomentMAC_Full. The corresponding DINO pair identity accuracies were {value(tdma,'AWGN_10dB','dino_pair_identity_accuracy'):.1%} and {value(FULL,'AWGN_10dB','dino_pair_identity_accuracy'):.1%}. Orthogonal scheduling is a substantial advantage when available.")
    add(f"**Among simultaneous methods, the conclusion depends on the metric.** Against unstructured PIT, Full gained pooled PSNR with positive 95% intervals at {regime(POOL,pit,credible=True)}. The advantage reversed under Rayleigh fading, where PIT led by {-cmp(POOL,'Rayleigh_10dB',pit)['delta']:.3f} dB. PIT had higher pair identification accuracy at all five equal-gain SNRs despite larger pixel BindingGaps. At 20 dB Full reduced the pixel gap by {-cmp(POOL,'AWGN_20dB',pit,'pixel_binding_gap_db')['delta']:.3f} dB but lost {-100*cmp(POOL,'AWGN_20dB',pit,'dino_pair_identity_accuracy')['delta']:.1f} percentage points of pair identity accuracy.")
    add(f"**The edge comparison is inconclusive.** Full had a smaller mean pixel BindingGap than Local at all six pooled conditions, with the 95% interval excluding zero only at {regime(POOL,local,'pixel_binding_gap_db',-1,True)}. Every pooled PSNR interval against Local included zero. Local retained higher mean DINO cosine in all six conditions. On hard COCO at 20 dB Full identified both sources in {results[NAMES[1]]['AWGN_20dB'][FULL]['dino_pair_identity_accuracy']:.0%} of pairs versus {results[NAMES[0]]['AWGN_20dB'][FULL]['dino_pair_identity_accuracy']:.0%} on random COCO. The algebraic argument alone cannot establish a visual binding gain.")
    add('A0, A5, A10, A15 and A20 denote equal-gain AWGN at the listed per-user dB values. R10 denotes independent Rayleigh amplitudes at 10 dB average SNR. The pooled view gives each of the 237 pairs equal weight. The 24 individual comparisons count four datasets at six channel conditions without counting the pool again.')
    table(['Comparator','Full higher PSNR / 24','95% CI above zero','Full lower pixel gap / 24',
           'Full higher pair ID / 24','Pooled higher PSNR regimes'],
          [[SHORT[m],total(m),total(m,credible=True),total(m,'pixel_binding_gap_db',-1),
            total(m,'dino_pair_identity_accuracy'),regime(POOL,m)] for m in MODELS[1:]])
    add('### Pooled PSNR differences in dB')
    add('Each cell gives Full minus the named comparator and the 95% paired bootstrap interval. Positive values favor Full.')
    table(['Channel']+[SHORT[m] for m in MODELS[1:]],
          [[label]+[interval(cmp(POOL,ch,m)) for m in MODELS[1:]] for ch,label in CH.items()])
    add(f"Compared with frozen random projections, learning the moment rows gave a positive pooled PSNR difference with intervals excluding zero at {regime(POOL,random,credible=True)}. All six pair identification intervals against the random baseline included zero.")
    add('### Exact PSNR wins by dataset')
    add('Entries use unrounded means. A dash indicates no qualifying regime. The confidence columns require the entire interval to lie on the indicated side of zero.')
    table(['Dataset','Comparator','Full higher','Full higher with CI','Comparator higher','Comparator higher with CI'],
          [[name,SHORT[m],regime(name,m),regime(name,m,credible=True),regime(name,m,direction=-1),
            regime(name,m,direction=-1,credible=True)] for name in NAMES for m in MODELS[1:]])
    add('### Does the edge branch improve binding?')
    add('Full minus Local, pooled by collision. Negative gaps and swap differences favor Full. Positive pair identity and DINO differences favor Full. Full trades two linear and two quadratic coordinates for four edge products. This comparison changes both the allocation and the interactions, so it cannot isolate a causal effect of edges alone.')
    table(['Channel','Pixel gap, dB','Latent gap, dB','Pixel swap','Pair ID','DINO'],
          [[label]+[interval(cmp(POOL,ch,MODELS[2],k)) for k in
            ['pixel_binding_gap_db','latent_binding_gap_db','pixel_patch_swap_rate','dino_pair_identity_accuracy','dinov2_cos']]
           for ch,label in CH.items()])
    add(r"""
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
""")
    alg=obj['algebraic_check']['summary']
    exact=alg['noiseless']
    add(f"The worst noiseless identity errors were {exact['max_quad_abs_error']:.3g} for the squares and {exact['max_edge_abs_error']:.3g} for edges. Every trial aligned globally. The table reports trial means. Local RMSE permits a sign per site. Pair RMSE permits one global swap.")
    table(['Noise level, dB','Local Δ RMSE','Wrong edge sign','Wrong site','Pair RMSE','All sites correct'],
          [[s]+[f'{v[k]:.5g}' for k in ('local_delta_rmse','edge_sign_error','site_swap_rate','pair_rmse','all_sites_aligned')]
           for s,v in alg.items()])
    ideal=obj['algebraic_check']['learned_10_10_4_ideal']
    exact=ideal['cases']['noiseless']
    add('### Checking the actual 10 + 10 + 4 projection layout')
    add(r"""For the learned W and directional row v, a separate test uses one independent 10-dimensional Gaussian field pair with raw ideal moments and no per-user branch normalization. Invert W after assigning signs to the ten projected magnitudes. Fixing the first projected sign positive leaves 512 representatives per vertex. The absolute edge product selects two endpoint representatives by searching the 512 × 512 possible products. The signed edge then fixes their relative orientation. We check agreement across all incident edges and propagate from a single root.

For invertible W with every coordinate of \(v^T W^{-1}\) nonzero, two inequivalent candidate pairs yield different bilinear polynomials in the two vectors of projected magnitudes, even after allowing an overall sign. Their equality is a measure-zero event under a joint continuous density. This generic argument uses the edge magnitudes as well as their signs. It assumes exact observations and says nothing about numerical stability.""")
    add(f"The learned square matrix had condition number {ideal['condition_number']:.3f}. The smallest absolute directional mixing coefficient was {ideal['min_abs_mixing_coefficient']:.5f}. All 930 noiseless edges selected the correct representatives at both ends, with worst absolute global difference error {exact['max_global_delta_error']:.3g}. The closest runner-up product missed by just {exact['min_runner_up_abs_residual']:.3g}. At raw 20 dB the fraction of edges independently selecting both exact sign patterns fell to {ideal['cases']['20']['edge_exact_both_candidates']:.2%}. This is a stringent discrete test of a single-edge search. The neural receiver below processes the full noisy grid jointly and never enumerates these candidates.")
    add(r"""
## 2B. Visual experiment

### Data and calibration

The training population uses the first 4,000 sorted-file indices after the shared seed-42 COCO train2017 shuffle. The cache stores the scaled posterior means from the frozen SD1.5 VAE on 256×256 RGB crops. A 2×2 pixel unshuffle maps 4×32×32 latents into 16×16 sites with 16 coordinates. Each coordinate uses its own training population mean and standard deviation. The held-out COCO validation shuffle uses its first 200 images for random consecutive pairs. The next 1,000 form a disjoint candidate pool. We repeatedly take the largest DINOv2 cosine among unused pairs and remove both endpoints. This hard split is deliberately selected on the same feature family used for evaluation. Its semantic scores reflect selection as well as reconstruction. Kodak24 center crops and ImageNet300 test indices 150–299 use consecutive pairs. All source images differ within pairs.

The following calibration decodes the original VAE latents without a channel. It measures the loss in the image representation alone. Reference embeddings recomputed from cached RGB images had minimum cosine above 0.9999 against the cached features.
""")
    table(['Dataset','Pairs','Mean source cosine','VAE PSNR','VAE DINO','VAE pair ID'],
          [[name,info['n_pairs'],f"{info['source_dino_cos_mean']:.4f}"]+
           [f"{obj['vae_reference'][name][k]:.4f}" for k in ('psnr','dinov2_cos','dino_pair_identity_accuracy')]
           for name,info in obj['datasets'].items()])
    add(r"""
### Channel, energy and architecture

Each MAC uses the same encoder instance independently on both inputs without identity, gain or partner information. The receiver sees the noisy weighted sum, noise level and sorted gains. A0–A20 use two unit gains. R10 draws independent positive amplitudes per pair with squared amplitudes exponential of mean one. Every model uses exactly the same pair order, noise realization and gains within a condition. Noise variance per real component is \(10^{-s/10}\). Equal gains provide no received-power ordering for conventional power-domain cancellation. We did not measure a separate SIC method.

The physical budget is 256 × 24 = 6,144 real uses. This is 3,072 complex uses per 196,608 RGB scalars, or complex CBR 1/64. Counting individual real uses gives 1/32. Each simultaneous user has symbol power one. Orthogonal slots give each TDMA user 3,072 real uses and symbol power two. Both users thus spend 6,144 energy units each in all methods, prior to fading. TDMA assumes an orthogonal schedule and a known gain for each slot.
""")
    err=max(max(r.values()) for r in obj['max_abs_user_energy_error'].values())
    add(f"The largest absolute energy error over all evaluation transmissions was {err:.5g} units. Every encoder uses an input linear map, a width-128 ConvNeXt block with a depthwise 5×5 convolution and 4× MLP, layer normalization and an output projection. The width-320 receiver uses a linear stem, fixed two-axis sinusoidal positions, a ConvNeXt block and two five-head global self-attention blocks with 3× MLPs. A shared trunk produces two 16-dimensional output slots jointly for simultaneous users. TDMA reuses one 16-dimensional decoder on both orthogonal slots.")
    layouts=['10 linear + 10 learned squares + 4 learned products','24 unrestricted',
             '12 linear + 12 learned squares','10 linear + 10 fixed squares + 4 fixed products','12 unrestricted per slot']
    table(['Key','Architecture','Transmitter','Trainable','Total','Last 250 L1 PIT'],
          [[SHORT[m],m,layout,obj['training'][m]['trainable'],obj['training'][m]['total'],
            f"{obj['training'][m]['final_loss_250']:.5f}"] for m,layout in zip(MODELS,layouts)])
    add(r"""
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
""")
    for name in [POOL]+NAMES:
        add('### '+name)
        table(['Channel','Model']+HEAD,
            [[label,SHORT[m]]+[f"{results[name][ch][m][k]:.4f}" for k in METRICS]
             for ch,label in CH.items() for m in MODELS])
    add("""## Reproduction

Run from the Track 2 directory using the existing offline GPU-3 wrapper.

```bash
./run.sh part2a_algebraic_check.py
./run.sh test_momentmac.py
./run.sh run_track2_momentmac.py
```

The driver reuses the first four raw 1,000-image latent shards and the cached test tensors if present, or recreates them through the shared loaders. It standardizes only the requested 4,000 images. The independent training and evaluation implementations are in `fit4k.py` and `measure4k.py`. Final weights are in `checkpoints/` and per-pair scores in `cache/`. With those available, `./run.sh run_track2_momentmac.py --summarize-only` rebuilds the tables. The benchmark does not use the separate training run's weights or its standardization statistics.""")
    Path(__file__).with_name('report.md').write_text('\n'.join(report))
