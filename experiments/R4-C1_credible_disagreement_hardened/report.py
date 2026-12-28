from seal import *
import csv
def report(root=ROOT):
    load=lambda p:json.load(open(root/p))
    read=lambda p:list(csv.DictReader(open(root/p)))
    summary=load('summary.json'); checks=load('checks.json')
    pre=load('predev.json')
    output=[]
    def put(s):output.append(s.strip()+'\n')
    def table(cols,rows):
        def row(a):return '| '+' | '.join(map(str,a))+' |'
        put('\n'.join([row(cols),row(['---']*len(cols))]+[row(r) for r in rows]))
    def pair(rows,key,scale=1):
        return ' / '.join(f'{r[key]*scale:.5f}' for r in rows)
    rep=[r for r in summary['core'] if r['code']=='rep']
    put("""# R4-C1 · Development challenge

**C1-A fails.** At the two independently selected channel states, immediate gains fit inside the nominal equivalence margin. The risk reduction against confidence-aware local deferral falls short of 0.010. Verification is already common at the noisy endpoint.

**C1-B fails.** Free exact state knowledge helps in short blocks. At the primary length of 50 packets, the advantage falls below 0.005. Charging 16 pilots reverses its sign against extra redundancy.

**Keep both holdouts sealed.** This CPU study used development data only. No confirmation entry was invoked. Positive risk contrasts favor the proposed receiver. Pairs below give three bits first, then five.""")
    text=[
        f"{pre['train']:,} model fit and {pre['cal']:,} calibration rows. Zero shared normalized keys. {checks['ledger_rows']:,} ledger rows.",
        f"Maximum absolute error {checks['max_parity_error']:.3g}. All review values match at six decimals.",
        f"Interior minus noisy endpoint in pp was {pair(rep,'vs48',100)}. Required at least 10 above each endpoint.",
        f"Risk reductions vs continuous local were {pair(rep,'gain_cont')}. Both miss 0.010.",
        "Matched gains against the strongest blind receiver were 0.00119 / 0.00267 at L = 50.",
        "At M = 16, L = 50, even unconstrained repetition lost to reallocation at both budgets.",
        "Both soft interfaces fail the hump and continuous-local criteria. The best achieved JSCC repeats the sign.",
        "Overall speech humps were −4.22 / −5.47 pp. All four speakers had positive blind contrasts.",
        "Both matched priors pass the point criteria. Natural-prior gain bounds include zero. Mismatch fails."
    ]
    table(['Gate','Verdict','Development evidence'],[[g,'PASS' if ok else 'FAIL',t] for (g,ok),t in zip(summary['gates'].items(),text)])
    put("""## Verification and equivalence

The three permitted R3 files contain aggregate tables and no task mapping. For new fits I assigned sorted ID intents alternating binary labels and used digit parity. These are explicit R4 choices. The R3 comparison below replays archived sufficient statistics separately. Differences between studies cannot be attributed solely to stronger receivers.

The 16 local bins split calibrated logit margins on each side of zero. Binary local sees just the sign. Verification costs 0.35 on the balanced task, selected on calibration. Each calibration search chose p* = 0.48, the only eligible repetition state at either budget. Both interior peaks were fixed at 0.44. Gain intervals below use paired 10,000-resample unit bootstraps. Hump entries compare 0.44 against 0.48 and 0.02, in pp. Brackets after risk gains give simultaneous one-sided lower limits.""")
    def risk(r,k):return f"{r[k]:.5f} [{r[k+'_lower']:.5f}]"
    table(['Code','n','Hump vs endpoints','Immediate pp [90% CI]','Gain vs binary','Gain vs continuous'],
        [[r['code'],r['n'],f"{100*r['vs48']:.2f} / {100*r['vs02']:.2f}",f"{100*r['imm_cont']:.3f} [{100*r['imm_cont_lower']:.3f}, {100*r['imm_cont_upper']:.3f}]",
          risk(r,'gain_binary'),risk(r,'gain_cont')] for r in summary['core']])
    put("""The local controls have identical immediate predictions here. Both nominal TOSTs pass. The five-bit result does not survive the supplementary 12-way Bonferroni correction. See [TOST](tost.csv), [selection](selection.csv), [endpoint bounds](core.csv) and [state tables](by_state.csv).

The remote word model reached 90.27% and the intent verifier 94.87%. Local accuracy rose from 61.40% to 70.90%, 81.50% and 90.20% across the four capacities. Full word and character features leave a 0.067 pp gap. At that first tested capacity with no positive communication gain, mixture risk increases by 0.00034 / 0.00045. The sweep cannot identify a finer crossover. See [capacity](capacity.csv).""")
    put("""## Causal CSI boundary

For a repeated decision the unanimous probability is independent of that decision. The two disjoint unanimous events give u = (1−p)ⁿ + pⁿ. Thus k unanimous observations in t past packets weight each prior by uᵏ(1−u)ᵗ⁻ᵏ. Exact binomial history averaging reproduces the [R3 counterexample](attack.csv), including incremental 16-pilot gains of 0.000780 / 0.000625.

For any encoder, the marginal word likelihood averages W(r | f(x),p) over calibration bins x. FullObs uses the joint likelihood of the received word and local bin, summing out V unless a call actually returns it. The receiver mixes current action costs against the prior from past packets, observes the selected action's response, then updates. Pilots initialize that prior by binomial likelihood. No feedback or future packet is used.

The table compares exact CSI against the same repetition code with FullObs. It reports unconstrained gains and simultaneous lower limits from [the supplementary grid](grid_intervals.csv). The primary gate also requires common call volume and all competing codes.""")
    intervals=read('grid_intervals.csv')
    table(['L','3-bit gain','Lower','5-bit gain','Lower'],[[L,*[f"{float(r[k]):.6f}" for r in intervals if r['L']==str(L) and r['contrast']=='equal_payload' and r['code']=='rep' and r['matched']=='0' for k in ('gain','lower')]] for L in [1,10,50,200]])
    put("""At L = 50, matched G4 lower limits against the strongest competitors were −0.00290 and −0.00098. The calibration knapsack randomizes at tied benefits. For actual paired causal matching a common calibration call target sets integer block quotas with cumulative rounding. Decisions are forced only at exhaustion or when all remaining slots are needed. This feasible schedule has no optimality guarantee.

### Charged pilots

Each entry is blind risk minus pilot risk for repetition on shuffled traffic. Reallocation spends nL + M uses in both arms. Deduction holds total uses at nL. A dash means pilots alone exceed the budget.""")
    rows=[]
    for L in [1,10,50,200]:
        for M in [8,16,32]:
            g=[r for r in summary['pilots'] if r['traffic']=='random' and r['L']==L and r['M']==M and r['code']=='rep' and not r['matched']]
            rows.append([L,M,*['—' if r[k] is None else f"{r[k]:.6f}" for k in ('benefit','fixed_nL_gain') for r in g]])
    table(['L','M','Reallocate 3','Reallocate 5','Deduct 3','Deduct 5'],rows)
    put("""The prespecified cell uses 166 / 266 bits. Before matching calls, pilot risk was 0.24644 / 0.22615 versus 0.24439 / 0.22523 after reallocation. With matched calls, primary gains against the strongest blind alternatives were −0.00295 / −0.00114. See [all codes and schedules](pilot_grid.csv), [primary intervals](paired_csi.csv) and [block metrics](blocks.csv).

In the full 3,100-packet stress stream, adjacent intent sharing rose from 0.77% shuffled to 95.16% raw. At L = 50, repetition FullObs channel MSE rose from 0.004734 to 0.004843 and 0.003027 to 0.003144. This is slight degradation on one ordering. It does not establish spurious change detection. [Traffic diagnostics](traffic.csv) include OOS packets. Balanced risks use the 3,000 ID packets in their relative file order or frozen permutation.

At equal AWGN energy n with continuous observations, the L = 50 exact-CSI risks were 0.22778 / 0.20825 for BPSK and 0.23840 / 0.21833 for continuous amplitude. The corresponding FullObs risks were 0.22786 / 0.20835 and 0.23826 / 0.21843. The analog signal has higher peak power. See [boundary](boundary.csv) and [resource accounting](resources.csv).""")
    put("""## Speech and OOS

Each LOSO fold uses 1,200 fitting and 300 calibration utterances across three speakers. The remaining 500 are evaluated once. Hump is the smaller endpoint contrast. Local gain uses continuous margins. Blind gain pairs simulated FullObs and exact CSI at L = 50. Conditional accuracy averages verifier correctness over actual deferred mass.""")
    table(['Speaker','n','Hump pp','Local gain','Blind gain','Deferred accuracy'],[[r['speaker'],int(r['n']),f"{100*r['hump']:.2f}",f"{r['local_cont']:.5f}",f"{r['blind_gain']:.5f}",f"{100*r['conditional_acc']:.2f}%"] for r in summary['speech']])
    put(f"""Lucas loses to local deferral at both budgets. Four speaker clusters give weak population evidence. See [fold metrics](speech.csv).

OOS false acceptance costs 1 and false rejection 0.1. Only {pre['oos_count']} calibration positives were available. Class-conditional counts shrink toward independent marginals with 20 pseudo-observations. Before opening development text, calibration fixed c = {pre['oos_c']:.8f} inside (0, 1/11). The mismatch row keeps the natural policy fixed at 15% prevalence. The comparator is the lowest-risk nonverifying candidate. FAR denotes false acceptance among OOS units.""")
    table(['Prior','n','Calls %','Gain [lower]','FAR %','Baseline FAR %'],[[r['scenario'],r['n'],f"{100*r['verify']:.2f}",risk(r,'gain'),f"{100*r['far']:.2f}",f"{100*r['far_base']:.2f}"] for r in summary['oos']])
    put(f"""The [OOS intervals](oos.csv) show that natural-prior improvements are fragile. The char-128 novelty SVM hit 1,000 iterations. A calibration-only convergence diagnostic took 2,729 iterations and changed one threshold decision. All reported policies retain the original fit.

## Release and reproducibility

[Prospective power](power.csv) fell below 80% for {summary['below80']} of {summary['power_count']} contrasts under the registered alternatives. The projections use development variance, N = 5,493 for text and two independent speaker clusters for 1,000 speech units. Only 15 blocks are available at L = 200 in balanced development. Training and calibration variability are outside the conditional intervals.

The training file has 27 duplicate keys and 15,017 normalized groups. The manifest supports zero external overlap. Independent signed holdout attestation remains outstanding. The guard recorded 6,000 denied parent-directory metadata checks during WAV path resolution and zero prohibited file attempts. No holdout data were accessed.

[Protocol](protocol.json) · [Methods and raw schema](METHODS.md) · [Verification](verification.json) · [Lock](dev_lock.json) · [Access log](audit_access.json)""")
    Path('REPORT.md').write_text('\n'.join(output))
if __name__=='__main__':report()
