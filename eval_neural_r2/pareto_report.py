"""Render the Pareto tables directly from the machine-readable results."""
from pareto_analysis import PRIMARY, NEURAL, CONTRASTS, ENDPOINTS, contrast
from pareto_b3 import B3, B6
from plan import F, S, M, MF, A2, A3, G

NAMES = {F:'Frozen', S:'Prog', MF:'A3 matched to Frozen', M:'A3 matched to Prog',
         A3:'A3', G:'A2_FBL', A2:'A2_OLLA', B3:'B3', B6:'B6'}


def title(a,b):
    return f'{NAMES[a]} vs {NAMES[b]}'


def report(result, stats, thm):
    tabs = result['groups']
    history = result['matching_frozen']['history']
    lines = []
    def section(*text):
        for paragraph in text:
            lines.extend([paragraph, ''])

    def table(header, rows):
        lines.extend(['| '+' | '.join(header)+' |', '|---|'+'---:|'*(len(header)-1)])
        for row in rows:
            assert len(row) == len(header)
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')

    labels = [s+'/'+r for s,regs in PRIMARY for r in regs]
    def diff(label, a, b, metric):
        return tabs[label][a]['all'][metric]-tabs[label][b]['all'][metric]

    def wins(a,b,metric):
        return sum(diff(l,a,b,metric)*(1 if metric=='psnr' else -1)>0 for l in labels)

    section('# Frozen and progressive PLH at matched wireless cost',
            f"Across the 11 primary fading and blockage cells, Frozen had higher mean PSNR than Prog in **{wins(F,S,'psnr')}/11** and Prog had fewer holds than Frozen in **{wins(S,F,'hold_pct')}/11**. These are descriptive counts at the same nominal grant. The matched comparisons below use each policy’s own A3 budget.",
            'Frozen uses the original DCVC-RT weights. Prog is the erasure-tuned S2_PLH checkpoint. A3 uses the monolithic controller with incremental redundancy. A2_FBL uses one transmission. B3 and B6 use H.265 and H.266/VVC respectively, with OLLA, RPS and RPR.',
            '## Primary comparisons',
            'Differences are PLH minus comparator. Lower hold and higher PSNR favor PLH. Counts cover Xiph (7 regimes), DAVIS (2) and HD720 (2), excluding AWGN. Significant wins use two-sided Holm-adjusted p ≤ 0.05 within each suite and endpoint.')
    tally = []
    for a,b in CONTRASTS:
        families = stats['comparisons'][contrast(a,b)]
        row = [title(a,b)]
        for metric in ENDPOINTS:
            cells = [q for s,_ in PRIMARY for q in families[s+'/all']['endpoints'][metric].values()]
            good = [q for q in cells if q['delta']*(1 if metric=='hold_pct' else -1)<0]
            row.append(f"{len(good)} / {sum(q['reject_05'] for q in good)}")
        tally.append(row)
    table(['Contrast','Hold wins / significant','P10 wins / significant','Mean wins / significant'],tally)
    gaps = [c['all']['tx_full_psnr_gap'] for c in thm['comparisons'][contrast(F,MF)]['cells'].values()]
    section('Frozen reduced holds relative to its matched A3 in all 11 primary cells. The reduction was significant in all seven Xiph regimes. The small positive mean PSNR differences did not reach significance in any cell. These tests do not establish equivalence. Prog reduced holds significantly in ten cells and had lower mean PSNR in all eleven.',
            f'Across the 18 theorem cells, the mean TX full PSNR difference between Frozen and its matched A3 ranged from {min(gaps):+.3f} to {max(gaps):+.3f} dB. This comparison controls the checkpoint while allowing the policies to adapt their source and reference choices.')

    section('### Quality and continuity at the nominal grant',
            'Each cell shows mean RGB PSNR in dB / held frames in percent. Only the PLH columns use the same nominal grant. The two comparator columns use the separately selected peaks below.')
    def pair(z):
        return f"{z['psnr']:.3f} / {z['hold_pct']:.3f}"
    table(['Cell','Frozen','A3 matched to Frozen','Prog','A3 matched to Prog'],
          ([l]+[pair(tabs[l][a]['all']) for a in (F, MF, S, M)] for l in labels))
    excess = {l:h[-1]['difference'] for l,h in history.items()}
    largest = max(excess, key=excess.get)
    section('## Charged RE matching',
            f"All {len(history)} cohorts meet the lower bound. {sum(x==0 for x in excess.values())} match exactly and {sum(x>8 for x in excess.values())} exceed Frozen by more than 8 RE/frame. The largest excess is {excess[largest]:.3f} RE/frame on {largest}.",
            'Each search uses the complete cohort for that row. Starting at nominal, Frozen’s comparator takes the first 8-RE peak on the grid whose total charge meets or exceeds Frozen’s. Every lower trial from nominal is recorded in `matching_frozen.history`. No outcome metric enters the search. The grid constrains the peak increment. Changes in retransmission and allocation can move mean charge by more than 8 RE.',
            'Prog retains the published A3_Matched comparison. All charges are RE per frame. The preceding column shows A3 minus Frozen one peak step earlier. A dash indicates that nominal already met the target.')
    def matched():
        for label,hist in history.items():
            h = hist[-1]
            tab = tabs[label]
            yield [label,h['peak'],f"{h['mean_RE_S2']:.3f}", f"{h['mean_RE_A3']:.3f}",
                   f"{h['difference']:+.3f}", f"{hist[-2]['difference']:+.3f}" if len(hist)>1 else '—',
                   tab[M]['peak'],f"{tab[S]['all']['mean_re']:.3f}", f"{tab[M]['all']['mean_re']:.3f}"]
    table(['Cell','Peak F match','Frozen','A3 F','Excess','Preceding Δ','Peak P match','Prog','A3 P'],matched())

    section('## Paired effects',
            'Each entry gives the mean difference, paired hierarchical bootstrap 95% interval and Holm p. P10 is computed within each run. All tests use 30 Xiph, 30 DAVIS or 12 HD720 clips. We pair seeds 0–2 except for B6, where only seed 0 covers every clip. The seed effect is unidentifiable for that comparison. Secondary B6 models use all 50 available clip-seed pairs per Xiph and DAVIS regime, with a separate fit on their ten complete three-seed clips. HD720 has no additional B6 seeds.',
            'The bootstrap resamples clips and then paired seeds within clip for 20,000 draws. Exact two-sided tests flip clip-average contrasts, including ties. The mixed model fits crossed clip and seed random intercepts by constrained REML. Its balanced fixed-effect estimate equals the paired mean. Exact counts, raw p, Holm p, variance estimates, Wald intervals and the secondary DAVIS window are in `stats_pareto_r2.json`.')
    def effect(q):
        lo,hi = q['bootstrap95']
        return f"{q['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], {q['holm_p']:.4g}"
    for a,b in CONTRASTS:
        section('### '+title(a,b))
        families = stats['comparisons'][contrast(a,b)]
        rows = []
        for s,regs in PRIMARY:
            endpoints = families[s+'/all']['endpoints']
            for reg in regs:
                qs = [endpoints[m][reg] for m in ENDPOINTS]
                se = ' / '.join(f"{q['mixed']['se']:.3f}" for q in qs) if b!=B6 else '—'
                rows.append([s+'/'+reg,*map(effect,qs),se])
        table(['Cell','Δ hold pp','Δ P10 dB','Δ mean dB','Mixed SE in same order'],rows)

    section('## Empirical Theorem 1 check',thm['protocol'],
            '**Shared weights do not enforce equal full distortion.** The controller can change scale, QP and reference history. The measured TX full PSNR gap below tests the premise directly. A nonzero gap limits the interpretation of the sign check. Even a zero mean gap would not imply framewise equality.',
            'The all-frame comparison spans 18 cells including six Xiph AWGN controls and HD720 AWGN. Split sensitivity restricts both arms to the same PLH split slots.')
    def fmt(v):
        return '—' if v is None else f'{v:.4f}'
    rows = []
    for a,b in NEURAL:
        checks = thm['comparisons'][contrast(a,b)]['checks']
        for scope in ('all','split'):
            for metric in ('hold','psnr'):
                z = checks[scope][metric]
                rows.append([title(a,b),scope,metric,f"{z['correct']}/{z['n']}",fmt(z['accuracy']),
                             fmt(z['pearson']),fmt(z['spearman'])])
    table(['Contrast','Slots','Endpoint','Sign hits','Accuracy','Pearson r','Spearman ρ'], rows)
    for a,b in NEURAL:
        section('### '+title(a,b)+' on all frames')
        rows = []
        for label,c in thm['comparisons'][contrast(a,b)]['cells'].items():
            z = c['all']
            rows.append([label, c['split_frames'],fmt(c['L_over_A']),fmt(z['delta_thm']),
                         *[f"{z[k]:+.4f}" for k in ('delta_hold_pp','tx_full_psnr_gap',
                                                   'realized_delivery_advantage_db','delta_psnr')]])
        table(['Cell','Split frames','L/A','Margin','Δ hold pp','Full gap dB','Delivery dB','Δ mean dB'],rows)

    section('## Grant curves',
            'Each curve uses all six grants at seed 0. PCHIP integrates the increasing frontier on common log charged RE for BD-PSNR and common quality support for BD-CBR. Positive dB and negative percent favor PLH. The JSON records overlap ranges and frontier sizes.',
            'B3 uses the nominal R2 export, the original ten Xiph clips from the R1 grant cache and CPU x265 runs for the twenty additional clips at the five remaining grants.')
    rows = []
    for scope,tab in result['bd'].items():
        for a in (F,S):
            for b in (A3,A2,B3):
                z = tab[contrast(a,b)]
                rows.append([scope,title(a,b),fmt(z['bd_psnr_db']),fmt(z['bd_cbr_pct'])])
    table(['Regime / clips','Contrast','BD-PSNR dB','BD-CBR %'],rows)
    section('## Single-seed Xiph sweeps',
            'Each entry is mean RGB PSNR in dB / hold percentage / mean charged RE over 30 clips. Speed uses TDLC. MIMO uses 8×2. Feedback labels give CRC tag bits and NACK-to-ACK probability. ACK-to-NACK is 0.01 for nonzero error settings and zero otherwise.')
    def triple(v):
        return f"{v['psnr']:.3f} / {v['hold_pct']:.3f} / {v['mean_re']:.2f}"
    for types,arms in [(('grant',),(F,S,A3,A2,B3)),(('price',),(F,S)),
                       (('speed','K1','MIMO'),(F,MF,S,M,A3,A2)),(('feedback',),(F,S))]:
        table(['Condition']+[NAMES[a] for a in arms],
              ([l]+[triple(tab[a]['all']) for a in arms] for l,tab in tabs.items() if l.split('/')[0] in types))
    section('## Coverage and reproduction',
            'The pre-extension cache contained 13,446 files including 1,152 additional A3 matching trials. Verify the originals with `sha256sum -c --quiet runtime/pre_pareto.sha256`.',
            f"The neural export includes all 12,294 original runs, {result['added_runs'][F]:,} additional Frozen runs and {result['added_runs'][MF]:,} selected A3 matches including aliases. It covers {result['frames']:,} neural arm-frames. Intermediate peaks remain cached. Conventional records are indexed separately.",
            'Run `bash pareto.sh` here to resume and export. Six neural workers each see one physical GPU, three on 1 and three on 3. Conventional x265 and analysis use CPU only. The original R2 results and summary are inputs or preserved references. Verify the reports and code with `sha256sum -c SHA256SUMS`.')
    return '\n'.join(lines)
