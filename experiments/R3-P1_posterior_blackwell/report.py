"""Mechanical gate evaluation and complete tables for both resolutions."""
import numpy as np
from estimators import DIFS


def breakdown(rows):
    return dict(n=len(rows),positive=sum(r['positive'] for r in rows),
                threshold=sum(r['threshold'] for r in rows),
                holm=sum(r.get('hit',False) for r in rows),
                simultaneous=sum(r.get('simultaneous_hit',False) for r in rows),
                law_positive=sum(r['law_positive'] for r in rows),
                negative_alignment=sum(r['alignment']<0 for r in rows),
                brier_worse=sum(r['brier_diff']>0 for r in rows),
                log_worse=sum(r['log_diff']>0 for r in rows),
                agreement_up=sum(r['agreement_diff']>0 for r in rows))


def gates(results,config):
    by_bin = {}
    for k in config['bins']:
        records,passes = {},{}
        for p in config['p']:
            rows = [r for r in results if r['dataset']=='CLINC150' and r['p']==p and r['bins']==k]
            hits = {r['target']+'/'+r['view']:r for r in rows if r['hit']}
            passes[p] = hits
            records[str(p)] = dict(overall=breakdown(rows),
                                   views={v:breakdown([r for r in rows if r['view']==v]) for v in config['views']},
                                   passing=list(hits))
        primary = passes[config['primary_p']]
        adjacent = {str(p):sorted(set(primary)&set(passing)) for p,passing in passes.items()
                    if p!=config['primary_p']}
        def two(keys):
            return len({x.split('/')[0] for x in keys})>=2
        recovery = [name for name,r in primary.items() if all(r[m+suffix]>=.8 for m in ('brier','log')
                    for suffix in ('_recovery','_paired_recovery'))]
        flags = dict(G1=True,G2=two(primary),G3=bool(primary) and len(recovery)==len(primary),
                     G4=any(two(keys) for keys in adjacent.values()))
        by_bin[str(k)] = dict(gates=flags,prevalence=records,recovered=recovery,adjacent=adjacent,
                              G3_status=('PASS' if flags['G3'] else 'FAIL') if primary else 'NOT_EVALUABLE')
    flags = by_bin[str(config['primary_bins'])]['gates']
    return dict(gates=flags,verdict='PASS' if all(flags.values()) else 'KILL',
                primary_bins=config['primary_bins'],primary_p=config['primary_p'],by_bins=by_bin,
                thresholds=dict(agreement=.005,brier=.001,log=.002,recovery=.8),
                fsdd=[{key:r[key] for key in ['target','bins','p']+DIFS}
                      for r in results if r['dataset']=='FSDD'])


def write_report(out,s,results,speakers,audit,python):
    dev = s['mode']=='dev'
    th = s['theory']
    main = s['by_bins']['2']
    lines = []
    add = lines.append
    def table(header,rows):
        add('\n| '+' | '.join(header)+' |')
        add('|'+'|'.join(['---']*len(header))+'|')
        for row in rows:
            add('| '+' | '.join(map(str,row))+' |')
        add('')
    add(f"# R3-P1 · Posterior sampling and downstream decisions ({s['mode']})\n")
    add(f"**{s['verdict']}** at p = 0.75. Binary bins are primary. Quartiles repeat the entire analysis separately.")
    for k,b in s['by_bins'].items():
        z = b['prevalence']['0.75']['overall']
        add(f"\nWith {k} bins, {z['positive']}/36 had all three positive differences, "
            f"{z['threshold']}/36 met all magnitude cutoffs, and {z['holm']}/36 passed after Holm correction. "
            f"{z['negative_alignment']}/36 had negative alignment. "
            f"Agreement increased in {z['agreement_up']}/36, Brier worsened in {z['brier_worse']}/36 "
            f"and log loss worsened in {z['log_worse']}/36.")
    add('\n## Gate decisions')
    table(['Bins','G1 exact','G2 prevalence','G3 recovery','G4 adjacent p','Paired overlaps at 0.65 / 0.85'],
          [[k,'PASS', 'PASS' if b['gates']['G2'] else 'FAIL',b['G3_status'],
            'PASS' if b['gates']['G4'] else 'FAIL',' / '.join(str(len(a)) for a in b['adjacent'].values())]
           for k,b in s['by_bins'].items()])
    add('G2 requires two distinct targets with qualifying target/view pairs. Each needs Δagreement ≥ 0.005, '
        'ΔBrier ≥ 0.001 and Δlog ≥ 0.002 bits, positive Holm step-down lower limits and adjusted p ≤ 0.05 for all three. '
        'G3 requires ≥80% Brier and log recovery on every hit under both tag comparisons. No hits leaves G3 unevaluable and blocks advancement. '
        'G4 requires the same two hits at 0.75 and a common neighboring p. All differences are Strong minus Weak. '
        'Positive loss differences indicate deterioration. These overlapping targets share observations, so family counts do not establish statistical independence.')
    if dev:
        add(f"\nConfirmation **NOT_RUN**. Holdout opens = {audit['holdout_opens']}. "
            'The CLI requires all primary gates, an explicit SHA-256 seal of dev_lock.json, matching frozen files and runtime, and a fresh single-use marker.')
    add('\n## A. Uniform six-state law\n')
    add('Each of 000, 010, 011, 100, 101 and 111 has mass 1/6 in (S,T,Y) order. '
        'The posterior resampling operators are K_w = p P_S + (1−p) P_1 and K_s = p P_S + (1−p) P_T, '
        'where P denotes conditional expectation and P_1 averages unconditionally. At p = 3/4 the scores are')
    table(['Channel','Agreement','Bits','Brier','Error'],
          [[m]+[f'{z:.12f}' for z in a] for m,a in th['scores'].items()])
    table(['Operator','Eigenvalues, ascending'],[[m,', '.join(f'{z:.12f}' if abs(z)>1e-14 else '0' for z in a)]
           for m,a in th['spectra'].items()])
    add('The increment K_s − K_w is positive semidefinite. The square increment K_s² − K_w² is indefinite. '
        'Agreement depends on the first power, while explained variance depends on the square. '
        'For centered Y, alignment is −1/108 and both projected squared norms equal 1/36. '
        'Thus B_s − B_w = (1−p)(5p−3)/108. '
        f"The rational identity holds at all 101 grid points. Maximum floating grid error is {th['grid_max_abs_error']:.3g}. "
        f"Maximum witness and identity error is {th['max_abs_error']:.3g}.")
    add('\nWrite h for binary entropy in bits. W(q) = h(1/2+q/6), '
        'L(q) = [h(2/3)+2h(1/2+(2q−1)/6)]/3 and D = L−W. '
        'D″(q) ln 2 = 1/(9−q²) − 8/[3(9−(2q−1)²)] < 0. '
        f"D(0.6) = {th['log_gap_at_point6']:.12f}. The two roots give the open inversion interval "
        f"({th['log_interval_open'][0]:.14f}, 1). Brier inverts on (3/5, 1) and error on (3/7, 1).")
    add('\n### Minimum partial provenance\n')
    add('A binary tag depends only on the branch. Put Q = Pr(S branch | G). The sampled state is marginally independent of the branch. '
        'Given G, replace p by Q, with E Q = p. Optimize R = h(p) − E h(Q) over two-point laws. '
        'The threshold is zero wherever the original loss does not invert. The table gives bits at p = 3/4.')
    table(['Tag applied to','Loss','Minimum bits','Pr(G=1|S)'.replace('|',' given '),'Pr(G=1 given other)'],
          [[r['comparison'],r['metric']]+[f"{r[x]:.12f}" for x in ('rate_bits','g1_given_s','g1_given_other')]
           for r in th['thresholds']])
    add('For a fixed untagged Weak baseline let t = |2Q−1|. Strong Brier is 1/4−(1+2t²)/108 '
        'and error is 1/2−(1+2t)/18. Use Q = (1±r)/2 with weights giving mean p. '
        'For Brier r² = (3p²−1)/2, for error r = (3p−1)/2, and for log choose L((1+r)/2) = W(p). '
        'Then R* = h(p)−h((1+r)/2). This is optimal by Jensen. Entropy is decreasing and concave in t² and in t, '
        'and concave in 1−h(1/2+t/6) because atanh(t)/atanh(t/3) increases (the derivative ratio increases).')
    add('\nWith the same tag on both branches of both experiments, Weak error is affine in Q and the error threshold stays fixed. '
        'For Brier use r² = [6(2p−1)−1]/5 from E[(1−Q)(5Q−3)] = 0. '
        'For log, solve for a < p < b and λ > 0 such that F = h−λD has a common tangent at a,b and '
        '(b−p)D(a)+(p−a)D(b) = 0. The tangent bounds F above globally because F″ has exactly two roots, both between the contacts, '
        'with negative curvature outside them. The code verifies this after clearing denominators at every inverted grid point. '
        'Thus E h(Q) ≤ tangent(p) for E D ≤ 0, attained with Pr(Q=b) = (p−a)/(b−a). '
        'The 101-point curve, channel probabilities and constraint residuals are in provenance_curve.csv.')
    add('\n## B. Natural CLINC150 prevalence\n')
    add(f"All {s['n_text']} rows enter each target. The training JSON has no domain field. "
        'The 150 sorted in-scope names form ten consecutive groups of 15. The other positives are all in-scope intents and the first 75. '
        'OOS is negative in each. The mapping is frozen in frozen/targets.json. No class weighting, balancing or target selection was used.')
    add('\nLogistic models (C = 1) use training-only TF-IDF with minimum document frequency two. '
        'Redundant uses word unigrams and character 3–5 grams. Positional splits whitespace tokens after ceil(n/2), with separate lexical vocabularies. '
        'Specialist drops the upper half of word features by absolute S coefficient and renormalizes the rest. '
        'It can share low-weight features with S. Scores use training medians or quartiles with ties assigned right.')
    add('\n### Estimation and uncertainty\n')
    if dev:
        add('Five shuffled folds share the same assignments across targets. The renderer and downstream decoder both use the other four folds. '
            'For speech both view models, cut points and cell counts use the three other speakers. ')
    else:
        add('All models, quantiles and tables were frozen in dev. No confirmation row enters a fitted table. ')
    add('For each source, integrate over the fitted output law conditional on its selected view or over the marginal on erasure. '
        'Unseen view values fall back to the marginal. The decoder uses p Pr(Y=1|S′)+(1−p) Pr(Y=1|T′) for Strong, '
        'substituting the prior for the second term for Weak. Tags reveal which conditional to use. '
        'The decoder never receives the source label. Scores use squared probability error, bits with probabilities clipped at 10⁻¹² and 1−10⁻¹², '
        'and random classification ties. Agreement compares the sampled label directly to the source label.')
    add('\nIn the CSV, unprefixed scores use held-out sources. The law_ columns are analytic distributional functionals of pooled quantized counts, '
        'excluded from inference. With μ = E Y, u = E[Y|S]−μ and v = E[Y|T]−μ, '
        'alignment = E[uv], contrast = 2p(1−p)E[uv]+(1−p)²E[v²]. The law gives ΔBrier = −contrast and Δagreement = 2(1−p)E[v²]. '
        'These identities need not hold between fitted and held-out distributions. Recovery is (Strong−tagged Strong)/Δloss, '
        'paired recovery is 1−(tagged Strong−tagged Weak)/Δloss. Nonpositive denominators are blank and recovery can exceed one.')
    add('\nBootstrap draws use PCG64(314160), a 2000 × N integer array on [0,N) in input row order, shared across families. '
        + ('Each draw refits complement tables with repeated copies in their original folds. ' if dev else 'Frozen dev tables are held fixed. ')
        + 'For e = Δ*−Δ, basic limits are Δ minus reversed quantiles of e. Two-sided p is twice the smaller inclusive tail count at Δ, '
        'adding one to each count and dividing by 2001, capped at one. Within each endpoint, p and bin count, '
        'Holm uses the running maximum of (37−rank) times the raw p over 36 families. Ties take the earliest rank. '
        'Rank intervals use tails 0.025/(37−rank) and require step-down rejection. These are test-linked intervals. '
        'The simultaneous columns also give fixed Bonferroni limits across all 36. Extreme bootstrap tails have limited resolution.')
    totals = []
    for k,b in s['by_bins'].items():
        for p,rec in b['prevalence'].items():
            for label,z in dict(overall=rec['overall'],**rec['views']).items():
                totals.append([k,p,label,z['n'],z['positive'],z['threshold'],z['holm'],z['law_positive']])
    table(['Bins','p','View','N families','All positive','All cutoffs','Holm hits','Law positive'],totals)
    add('### All CLINC150 contrasts\n')
    add('A, B, L and E denote agreement, Brier, log loss in bits and error. Each row gives held-out differences. '
        'Full precision scores, recovery, intervals and p-values are in family_summary.csv.')
    def contrasts(rows):
        table(['Bins','p','Target','View','Alignment','Contrast','ΔA','ΔB','ΔL','ΔE'],
              [[r['bins'],r['p'],r['target'],r['view']]+[f'{r[x]:+.9f}' for x in ['alignment','contrast']+DIFS] for r in rows])
    contrasts([r for r in results if r['dataset']=='CLINC150'])
    add('## C. Speech\n')
    add(f"All {s['n_audio']} manifest WAVs from {', '.join(audit['speakers'])} passed SHA-256 checks. "
        'The four positive sets are 0–4, even digits, 0–3 and 6–9. A 25 ms Hann window, 10 ms stride and 256-point FFT '
        'give disjoint bins below 1500 Hz and from 1500 Hz through Nyquist. Features are temporal means and standard deviations of '
        'log power in 250 Hz bands. Each band group uses separately standardized logistic regression. '
        'Cluster percentile intervals enumerate all ordered resamples of speaker means conditional on the fitted models. '
        'There are too few speakers for precise population inference. Speech never counts toward G2.')
    contrasts([r for r in results if r['dataset']=='FSDD'])
    add('### Speaker breakdown at p = 0.75\n')
    table(['Bins','Target','Speaker','n','ΔA','ΔB','ΔL','ΔE'],
          [[r['bins'],r['target'],r['speaker'],r['n']]+[f'{r[x]:+.9f}' for x in DIFS] for r in speakers if r['p']==.75])
    add('All speaker rows are in speaker_summary.csv. Per-unit files preserve array order within each family. '
        'decoder_tables.csv gives each fitted cell count including empty cells.')
    add('\n## Execution\n')
    add(f"Seed {s['seed']}. CPU only. Run from the experiment directory with fresh output paths. "
        f"Verified {audit['verified_fold_tables']} held-out fold tables and {audit['unit_rows']} unit rows. "
        f"Maximum marginal or row-sum error was {audit['max_marginal_error']:.3g} on fitted and pooled laws.")
    if dev:
        add(f'\n```bash\nCUDA_VISIBLE_DEVICES="" {python} -B run_experiment.py --mode dev\n```')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
