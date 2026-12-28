from data import *
from lock import lock
from crossed import sensitivity
from stats import load_rows
s=read('summary')
events=read('audit_access')
wall=[(e['argv'][-1],e['end']-e['start']) for e in events if e['argv'][-1] in ('live','fresh')]
assert len(wall)==2
s['gpu_process_wall_s']=wall
s['gpu_wall_upper_s']=sum(t for _,t in wall)
s['deadline_sweep']=rows('deadline_sweep.csv')
s['forecast_degradation']=rows('forecast_degradation.csv')
s['interpretation']='GPU intervals include loading and pauses. Process walls additionally cover CPU imports and cleanup preceding the exit hook.'
aux=read('supplemental')
fresh=read('fresh_end')
san=read('sanity_check')
assert all(not e['blocked'] for e in read('audit_access'))
assert aux['terminal_audit']['max_error']<1e-9
s.update(supplemental=aux,fresh=fresh,total_gpu_seconds=fresh['total_gpu'],sanity=san,
    crossed_critical=sensitivity(load_rows(),s['contrasts']),runtime_within_budget=fresh['total_gpu']<=600,
    release='BLOCKED',g8_note='GPU workload fits. No single fully frozen end-to-end run after development planner revision.')
save('summary',s)
lines=[]
def add(t=''):lines.append(t)
def table(head,records):
    add()
    add('| '+' | '.join(head)+' |')
    add('|'+'|'.join(['---']*len(head))+'|')
    for r in records:add('| '+' | '.join(map(str,r))+' |')
    add()
def fmt(x):return f'{x:.3f}'
def vector(xs):return ' / '.join(map(fmt,xs))
def contrast(metric,p,base=0):
    return next(c for c in s['contrasts'] if c['metric']==metric and c['prior']==p and c['baseline']==policies[base])
def pair(m,k='pp'):return vector(contrast(m,p)[k] for p in priors)
def utility(m,p):return next(r for r in s['utilities'] if r['metric']==m and r['prior']==p)
def gains(m):return vector(utility(m,p)['gain_pp'] for p in priors)
g=s['gates']
add(f'''# R4-C3 | Reward curvature under measured service variation

**Development decision — block confirmation.** The prespecified smooth SLA gained {pair('sla')} pp over the forecast-blind portfolio (uniform / skewed). Both miss 5 pp. The same SD traces give {gains('exact')} pp for exact completion. On real BBH programs, a strict threshold alone did little for forecast value. Batching was cheap enough that a blind scheduler usually finished. These results do not establish a general curvature law.

All timing and scores use development data. GPU timing is live. Policy comparisons are model-based paired counterfactuals. The two columns of evidence have different limitations.
''')
reasons=[
 f"Toy and independent replay error {san['independent_error']:.3g}. {san['counterfactual_decisions']} replay decisions and {san['live_counterfactual_pairs']} live-dispatch prefix pairs checked.",
 "Frozen queue predictor ran before speculation. Its measured cost is charged on purchase. Channel traffic and reliability interventions are synthetic.",
 "Five sessions of 200 episodes per task, with actual mixed transitions, repairs and synchronized terminal work.",
 f"Uniform / skewed upper limits {pair('g1','upper')} pp exceed 0.5 pp. Equivalence is unproven.",
 f"SLA gains {pair('sla')} pp. Positive lower limits do not meet the effect-size requirement.",
 f"Full-state gains {pair('full')} pp and arithmetic gains {pair('root')} pp.",
 "At +1% both SLA gains fall below 3 pp. BBH also fails.",
 "At q=.75 and 70% early, uniform SLA has zero gain. Positive gain is required in both orientations.",
 f"{fresh['total_gpu']:.2f} GPU-s used. Runtime fits both hard caps. The planner changed after the live collection, and the fresh scoring pass was separate. A single fully frozen confirmation rehearsal remains unverified."]
table(['Gate','Decision','Evidence'],[(k,v,r) for (k,v),r in zip(g.items(),reasons)])
add('## Live execution')
add(f"""A800 physical GPU 1 only. Both GPU processes checked at least 30 GiB free before allocation. The first saw {read('gpu_start')['gpu'].split(',')[1].strip()} MiB and the second {read('fresh_start')['gpu'].split(',')[1].strip()} MiB. Model loading, warmup and session pauses are included in {s['gpu']['seconds']:.3f} s. Fresh dev renderer and DINO scoring took {fresh['seconds']:.3f} s. Together they used {fresh['total_gpu']/60:.3f} GPU-min. CPU analysis for the revised primary grid took {s['analysis_runtime']['seconds']:.2f} s. The two process intervals including CPU imports through the audit exit hook total {s['gpu_wall_upper_s']:.2f} s. Separate CPU checks and report generation are outside the GPU clock.

Each session randomly interleaved the three tasks and 50 trials per pattern (B2, B3, B4 and B3 with repair). Separation used cache release and 1.2 s sleep. The causal timing probe can enter B1 before arrival, switches to the received index once visible and stops to leave decode time. A wall-clock miss means measured duration exceeded D, even if a partial preview was possible. Meeting D alone says nothing about completion. Times below are milliseconds.""")
T=s['timing']
table(['Task','D','p50','p90','p95','p99','Live misses','Session median range','Lag 1 raw / normalized'],
 [(k,fmt(dl[k][0]/1e6),*map(fmt,t['duration_ms']),f"{100*t['miss']:.1f}%",vector([min(a[0] for a in t['session_ms']),max(a[0] for a in t['session_ms'])]),vector([t['lag1'],t['lag1_norm']])) for k,t in T.items()])
table(['Task','B1–4 median ms','B1–4 ratios','2→1 / 3→1 / 4→1 episodes','Repairs','Late packet at stop'],
 [(k,vector(t['med_ms']),vector(t['ratios']),' / '.join(map(str,t['transitions'].values())),t['repairs'],t['no_packet']) for k,t in T.items()])
table(['Task','Forecast µs','Setup µs','Probe dispatch µs','Extra planner µs','Repair µs','Decode or verify µs'],
 [(k,*[fmt(v/1e3) for v in (t['components_ns']['forecast_ns'][0],t['components_ns']['setup_ns'][0],t['dispatch_ns'][0],np.median(t['extra_dispatch_ns']),t['components_ns']['repair_ns'][0],t['components_ns']['decode_ns'][0])]) for k,t in T.items()])
add("""The extra dispatch charge is the median benchmark of a compiled planning call plus a terminal choice on held-in inputs, added conservatively per replay decision. Other component columns show live medians. Steps include CPU dispatch, conditioning copies, CUDA launch and synchronization. Lag 1 uses consecutive pairs within episodes, also divided by the batch median to separate batch changes from residual drift. Per-session quantiles and misses are in timing_summary.json.

SD used the archived 351.4812365 ms deadline and four arrival times, CLIP bank, fp16 512px UNet with classifier-free guidance 7.5, deterministic DDIM updates, CUDA graphs and VAE decoding. BBH used the preregistered warmup median setup plus 12 single-branch services plus verification. Packet times equal setup plus 6, 7, 9 or 10 such services. Candidate packets select one of four prompts or dev instances with offsets 0, 37, 74 and 111 modulo 150. Parsing and bank construction are offline. The receiver has candidate programs and no answer cache.

## Verification and scheduling

Every SHUFF7 instruction performs batched permutation routing followed by a signed linear code, ReLU and linear decoding. Each stage consumes its predecessor. Exact verification compares all seven assignments against an independent CPU swap list and checks the literal answer option. Each arithmetic AST has seven binary nodes. Stage one lifts the eight signed literals into registers. Seven ordered address-selection and gated arithmetic stages compute the root in float64. Only a completed, exactly matching integer earns credit. These small fixed-weight executors measure symbolic state transitions, with no claim of learned language reasoning.""")
table(['BBH metric','Accuracy by prefix, starting at zero (%)'],[(k,vector(np.array(v)*100)) for k,v in s['curves'].items()])
add(f"""Each policy receives actual replay elapsed time, past service durations and batch sizes, retained branch depths, the public packet law and observed nonarrival. All B=1…4 shapes fit the measured memory envelope. Admission is static after the memory check. No varying memory pressure is modeled. At a decision, every legal nonempty branch subset and waiting to the next opportunity compete. The receding planner scores repeated-subset continuations with a possible wait, conditions probability on survival, and updates speed from completed services. It replans after each step. After arrival the optimizer can stop, choose any saved true preview, continue, switch conditioning or re-noise from compatible cached prefixes. Symbolic rollback to input is dominated by continuing the correct exact prefix and is pruned in optimization. Live probes measured real resets. No branch can supply a different program's answer.

The blind baseline selects its expected-utility maximizing rule among standard, rolling (faster speed adaptation), mixed tree with repair (different crossing rule) and conservative preview stopping. Selection integrates 4 times × 4 actions × 5 training paths. The aware baseline has the same portfolio, with purchase chosen before observing the signal. It compares the no-buy expectation with the two posterior-optimized rules weighted by forecast probability, including acquisition cost. Ties within 1e-12 favor no purchase. This is Bayes optimization within a finite rollout class. Global Bellman optimality is unproven. The adversarial tests permute future times holding the observed prefix fixed. Arrival action is integrated only after the common speculation spine. The deliberately ineligible oracle has a timed true-action-first replay in clairvoyant_episodes.csv. The oracle column in utilities.csv relaxes time and uses the best realized endpoint as an upper bound.

Each held-out timing session uses the other four to estimate median costs by B and five empirical paths at speed ranks 10/30/50/70/90%. Counterfactual service equals the requested batch median times the held-out step's measured ratio to its own batch median. The original order, setup, decode, verification and acquisition costs are retained. Beyond the observed sequence the episode's median ratio is used. Unobserved repairs use the training median. This transfer assumption preserves bursts but cannot identify all unmeasured transitions. The four timing shapes were profiled directly. The named policies use counterfactual replay. The live probe ran separately.

An initial two-step cap made the mixed rule wait through the arithmetic horizon. The diagnostic is preserved in initial_diagnostic/. I removed the cap, gave both schedulers the same training-only rule search and reran the grid without changing timing data, thresholds or deadlines. This development revision prevents a clean prelaunch freeze claim.

## Finite utility and simultaneous inference

DINOv2 dev scores are split by seed modulo four. The held-out score is transformed before averaging. SLA uses sigmoid(40 × (score − τ)), with step-7 training p90 thresholds {vector(s['calibration_tau'])}. An empty image and a miss score zero. The archived wrong-prompt repair measurements lack a complete source-by-target grid. We use per-seed means across available destinations as exchangeable repair proxies for all wrong sources. This approximation cannot validate arbitrary repair quality. Actual terminal repair choices are counted below.

All gains are aware minus comparator in percentage points. Each nominal comparison uses 1,000 paired traces, common channel draws and exact weighting of the four actions. Balanced regimes and synthetic q=.85 are nominal. The paired bootstrap samples five sessions with replacement, then 200 traces within each sampled session, 10,000 times. A maximum absolute standardized deviation across 26 contrasts gives critical value {s['critical']:.3f}. These simultaneous 95% bands condition on the fixed dev curves and fitted policy. Five short sessions give limited independent evidence. An additional bootstrap in crossed_sensitivity.csv also reweights the repeated base seed or program index. No inference treats prompts or policies as independent samples.""")
table(['Metric','Prior','Comparator','Gain pp','95% simultaneous band','Power','Sessions for 80%'],
 [(r['metric'],r['prior'],r['baseline'],fmt(r['pp']),vector([r['lower'],r['upper']]),'unidentified' if r['power'] is None else fmt(r['power']),r['sessions80'] or '—') for r in s['contrasts']])
add("""Prospective marginal power uses the fixed dev bootstrap SE and a normal approximation, retaining the simultaneous critical value and requiring both the point threshold and positive lower limit. Alternatives are zero for the 0.5 pp equivalence bound, +8 pp against blind and +6 pp against other policies. Session projections assume inverse square-root scaling and 200 traces per session. Some large alternatives exceed the remaining BBH headroom at current baseline accuracy. A zero-variance fallback tie cannot identify power. Joint 80% power is unestablished.""")
table(['Metric','Prior','Blind %','Aware %','Rolling %','Mixed %','Preview %','Clairvoyant %','Bought %'],
 [(m,p,*[fmt(100*utility(m,p)[k]) for k in ('blind','aware','rolling','mixed','stop')],fmt(100*aux['clairvoyant'][m+'_'+p]),fmt(100*utility(m,p)['purchase'])) for m in ['g1','sla','exact','full','query','root'] for p in priors])
add('The last two columns give the ineligible clairvoyant score and the fraction of episodes buying a forecast. The uniform prior assigns 25% to each action. The skewed prior assigns 40%, 25%, 20% and 15%.')
table(['Utility','Uniform pp','Skewed pp'],[(m,*[fmt(utility(m,p)['gain_pp']) for p in priors]) for m in ['sla']+['g'+str(gamma) for gamma in cfg['powers']]+['exact','full','query','root']])
add('The power curve apart from the γ=1 gate and exact completion are exploratory contrasts. Only SLA tests the finite high-curvature claim. No single critical exponent is inferred.')
add('## Deadline and forecast attacks')
slacks=rows('deadline_sweep.csv')
table(['Metric','Prior',*[str(x)+'%' for x in cfg['slack']]],[(m,p,*[fmt(float(r['gain_pp'])) for r in slacks if r['metric']==m and r['prior']==p]) for m in primary for p in priors])
add(f"""A separate 4 ms setup perturbation keeps arrivals and D fixed and reoptimizes the portfolio. Uniform / skewed gains become {vector(aux['overhead_pp']['sla_'+p] for p in priors)} pp for SLA and {vector(aux['overhead_pp']['exact_'+p] for p in priors)} pp for exact completion. The original deterministic effect size does not transfer directly to these service rates.

A frozen logistic rule reads a serialized backlog and rate before speculation. Load-to-rate ratios 7 and 9 imply 0.85 and 0.15 early probabilities. The queue prefix is synthetic and drives the regime generator. Timing includes local descriptor read and inference, with no radio transport measurement. The forecast stress grid independently uses synthetic symmetric errors and Bayes prior adjustment. Confusion counts are true early/predicted early, early/late, late/early and late/late. ECE uses the two posterior bins. Information is in bits.""")
table(['Live probe','EE','EL','LE','LL','Accuracy','ECE','MI'],[(k,*[t['forecast'][key] for key in ['EE','EL','LE','LL']],*[fmt(t['forecast'][key]) for key in ['accuracy','ece','bits']]) for k,t in T.items()])
stress=rows('forecast_degradation.csv')
table(['Synthetic q','Early prior','EE','EL','LE','LL','Accuracy','ECE','MI bits'],
 [(r['q'],r['early'],*[r[k] for k in ('EE','EL','LE','LL')],*[fmt(float(r[k])) for k in ('accuracy','ece','bits')]) for r in stress if r['metric']=='sla' and r['prior']=='uniform'])
add('The same channel draws are paired across tasks and priors. The following decision values are gains in pp over blind after purchase costs.')
table(['Metric','Prior','q=.75, 30% early','q=.75, 70%','q=.65, 20%','q=.65, 80%'],
 [(m,p,*[fmt(next(float(r['gain_pp']) for r in stress if r['metric']==m and r['prior']==p and float(r['q'])==q and float(r['early'])==e)) for q,e in [(.75,.3),(.75,.7),(.65,.2),(.65,.8)]]) for m in primary for p in priors])
a=aux['terminal_audit']
archived=load_sd()[0][:,:,1:9].mean((0,1))
add(f"""All 120 regime/prior grid rows, including q=.85 and purchase fractions, are in forecast_degradation.csv. Zeros include cases where the forecast is declined. The full deadline grid has 72 rows.

## Rehearsal, audit and limitations

The independent terminal reconstruction checked {a['policies_checked']:,} policy records, with maximum primary score error {a['max_error']:.3g} and {a['repairs']} selected SD repair endpoints across the grid. A second GPU phase regenerated all 1,536 true previews for seeds 0–47. It decoded the predicted clean sample at each stage and scored normalized DINOv2-with-registers CLS cosine against each branch's own final output. This is a timing rehearsal. Its fidelity curve differs materially from the archive. The permitted inputs do not establish identical preview extraction and preprocessing.

* Archived means by step are {vector(archived)}.
* Fresh means by step are {vector(fresh['means'])}.
* Holding policy choices and calibration fixed, fresh SLA gains are {vector(a['fresh_nominal_pp']['sla_'+p] for p in priors)} pp. These are a sensitivity check only. The primary estimates use the requested archived cache.

The first portfolio replay grouped 8,431 arithmetic batches across incompatible register stages. The diagnostic is preserved in pre_depth_check/. Restricting every rule to the equal-depth groups actually executed on GPU left {san['arith_unequal_depth_masks'][0]} unequal-depth batches out of {san['arith_unequal_depth_masks'][1]} speculative decisions. The profiled arithmetic executor groups equal-depth registers. Prompt slicing, state copying and verification are charged. No DINO score, future packet, BBH reference or true error is a scheduling feature.

**Files and reconstruction.** Run stages through `bash run.sh --mode dev STAGE` from this directory. The live and fresh stages are single-run guarded. The analysis stage fits the policies and uses the measured per-session CPU charges from pre_depth_check/calibration.json to fix replay costs. The verify stage recomputes primary statistics directly from the two eval CSVs. Supplemental reconstructs terminal scores and runs the 4 ms attack. Audit checks causality, integrity and the seed manifest. Report assembles this document and the lock. The final replay repeated analysis, verify, supplemental and audit after the two GPU stages. The report stage then froze the results. Run only on copies for reproduction.

* live_timing_episodes.csv stores synchronized nanosecond traces. Each steps tuple holds branch IDs, dispatch ns, preparation ns including any repair, compute ns, end ns and observed packet or null. Subtract the separately recorded repair cost once when calibrating.
* Eval files use blind, aware, rolling, mixed and stop order. A pipe splits policies, dots split actions within endpoints and completion times. The decimal miss mask uses one bit per action. Each hex plan digit encodes the pre-arrival branch subset with zero for wait. Only nominal rows include all baselines. Endpoint labels, purchase rules and service fits are in calibration.json.
* audit_access.json records Python audit-hook open events, dev RNG seeds and blocked attempts. The stat wrappers guard dataset paths. The application audit does not cover native file access, shell inspection or interpreter startup. The guard denies confirmation without external pinned authorization. No release digest or active confirm evaluator exists in this dev build.
* dev_lock.json records the final dev sources, input, model and result hashes. It is a retrospective development lock. The live GPU measurements and CPU revision did not occur in a single immutable preregistered invocation.

**Decision.** Keep confirmation sealed. Positive finite-utility gains below the required magnitude and a large exploratory completion gain do not establish deployment value across both tasks.""")
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
lock()
