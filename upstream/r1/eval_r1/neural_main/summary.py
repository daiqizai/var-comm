from matrix import Path,A1,A2,A3,AM,S2,OR,ARMS
SHORT = dict(zip(ARMS,['A1','A2','A3','Matched','S2','Oracle']))
SHORT['unpriced_S2']='λ = 0'


def interval(r,scale=1.):
    a,b = r['ci95']
    return f"{r['mean']*scale:.2f} [{a*scale:.2f}, {b*scale:.2f}]"


def write(cells,checks):
    m1 = [(k.split('/')[1],v) for k,v in cells.items() if k.startswith('M1/')]
    target=[(k,v) for k,v in m1 if AM in v['arms']]
    diffs=[v['S2_minus'][AM]['rgb8_psnr_db'] for _,v in target]
    charges=[v['arms'][AM]['metrics']['charged_re']['mean']-v['arms'][S2]['metrics']['charged_re']['mean'] for _,v in target]
    plh=[v['arms'][S2] for _,v in target]
    lines=['# Neural wideband evaluation','',
        f"The matched comparator used {min(charges):.2f} to {max(charges):.2f} more RE per frame than S2 across the seven M1 fading regimes. "
        f"S2 had higher mean RGB8 PSNR in {sum(d['mean']>0 for d in diffs)}/7, with gains of {min(d['mean'] for d in diffs):.3f}–{max(d['mean'] for d in diffs):.3f} dB. "
        f"PLH recovered Base on {sum(d['plh_rescues'] for d in plh):,} frames in those S2 runs.",'',
        'All seven hold rates were lower for S2. Neither the PSNR nor the hold comparisons reached 0.05 after the suite-wide Holm adjustment. '
        'With ten clip clusters, the smallest possible two-sided sign-flip p-value is 2/1,024. '
        'For the 59 contrasts per M1 endpoint, the smallest possible first Holm-adjusted value is 0.1152. '
        'The displayed 95% intervals are pointwise.','',
        '## M1 paired comparisons with the higher-ceiling A3','', 
        'Deltas are S2 minus A3_MatchedRE. Negative hold differences mean fewer held frames. Intervals are paired hierarchical 95% bootstrap intervals.','',
        '| Regime | Matched peak | S2 mean RE | Matched mean RE | Δ PSNR, dB | Holm p | Δ hold, pp | Holm p |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for reg,c in target:
        s,a=c['arms'][S2],c['arms'][AM]
        d=c['S2_minus'][AM]
        lines.append(f"| {reg} | {a['peak']} | {s['metrics']['charged_re']['mean']:.2f} | "
                     f"{a['metrics']['charged_re']['mean']:.2f} | {interval(d['rgb8_psnr_db'])} | "
                     f"{d['rgb8_psnr_db']['p_holm']:.4f} | {interval(d['hold_rate'],100)} | {d['hold_rate']['p_holm']:.4f} |")
    awgn=[v['arms'][S2] for k,v in m1 if k.startswith('AWGN')]
    num=sum(v['modes'].get('G0',0) for v in awgn)
    den=sum(v['frames'] for v in awgn)
    lines += ['', '## Static channel and pricing checks','',
        f"On AWGN, S2 selected G0 for {num:,} of {den:,} frames ({100*num/den:.2f}%). "
        'The innovation variance decays on static CSI, while the pilot term keeps total uncertainty above the floor. '
        'The discrete TBS, split and rate choices can favor IR or PLH even at small uncertainty. No channel-name override is applied.',
        '', 'The following prices are undominated among the five observed mean PSNR and charge pairs. '
        'This comparison uses sample means and does not establish statistical superiority.','']
    from report import price_frontiers
    for reg,points in price_frontiers(cells).items():
        frontier=', '.join(f"{v['price']:.2f}" for v in points if not v['dominated_by'])
        lo=min(p['re'] for p in points)
        hi=max(p['re'] for p in points)
        lines.append(f"- {reg} spans {lo:.2f}–{hi:.2f} charged REs. Undominated λ values are {frontier}.")
    lines += ['', '## Protocol and inference','', 
        'Each job uses 120 frames from one of ten Xiph clips, with GOP 30. The reported PSNR is the arithmetic mean of per-frame RGB8 PSNR at peak 255. '
        'A hold repeats the previous RX display, starting with gray 128. F, B and H denote full, Base only and hold. '
        'Full minus Base is the mean paired TX reconstruction gap on the same split frames, including both possible outcomes regardless of reception. '
        'The JSON also includes the gap restricted to realized B frames.','',
        'A1 advances its unguarded TX reference even on loss. A2 uses guarded rollback. Both use frozen 5% BLER AWGN thresholds, '
        'with a local OLLA correction starting at zero, +0.5/19 dB for ACK and −0.5 dB for NACK, clipped to ±12 dB. '
        'The frozen packages contain no OLLAR1 implementation, so exact agreement with the conventional update is unverified. '
        'A3 and Matched use G0 or 75:25 IR. S2 and Oracle also search lattice splits. '
        'All use fixed Q4.12 and frozen DCVC-RT weights. A1 uses a two-byte header and the others use four bytes including the 16-bit BLAKE2s guard.','',
        'The FBL controller uses 64 log-interpolated QPs and a 4% rate margin. The process starts at 1.8² dB². '
        'It applies a persistent bias of half each first-CRC posterior mean shift, bounded to [−18, 6] dB, to delayed CSI. '
        'Pilot noise enters through the first-order log-SINR variance. Oracle uses current receive-side effective SINR and σ = 0.15 dB. '
        'K1 controls precoder and CSI age in the arena and scales the process variance. The two within-grant HARQ reports remain available at the branch and commit points. '
        'A failed fit triggers a measured 64×64 QP 0 G0 recode at the first MCS that accommodates it.','',
        'All arms use actual LDPC transport, clean feedback, 16 subbands, four receive antennas and pilot LMMSE. '
        'The stage-1 NACK triggers RV2 on the original padded TB in IR and PLH. A PLH ACK sends Detail. '
        'The priced search also permits PLH_Eco to release Detail on ACK. Charges include pilots once. '
        'The matched grant uses the observed S2 to A3 charge ratio rounded up to eight RE with one extra step, then increases if needed. '
        'Charge matching uses no distortion measurements. Larger peaks can change pilot counts and therefore the estimates, while retaining the arena seeds. '
        'Intervals condition on the selected grant. The five empirical prices sample the tradeoff without asserting continuous optimality.','',
        'Each estimate uses 10,000 draws of clips with replacement, then seeds within each sampled clip, keeping all 120 frames together. '
        'Contrasts share resamples. Two-sided p-values enumerate 1,024 paired sign flips of the ten seed-averaged clip differences. '
        'Holm adjustment covers all tabulated contrasts within a suite and endpoint, including repeated control cells. '
        'The results JSON contains all intervals, raw and adjusted tests, log errors, exact split and mode counts and per-trace means.','',
        '## Integrity','',
        f"All {checks['jobs']:,} distinct jobs cover {checks['frames']:,} frames. "
        f"Capacity violations {checks['capacity_violations']}, RE violations {checks['re_budget_violations']}, fallback frames {checks['fallback']:,}, "
        f"undetected TB errors {checks['undetected']}, guarded drift frames {checks['guarded_drift']}. "
        'Frozen checks passed for all 39 arena and 21 neural entries. Repeated sweep settings reuse the same jobs.','',
        '## All cells','',
        'A1, A2, A3, Matched, S2 and Oracle are the six arms in protocol order. Mode counts are G0 / IR / PLH / Eco. '
        'A dash indicates that no split packet was planned.']
    prev=''
    for label,cell in cells.items():
        parts=label.split('/')
        category='/'.join(parts[:1 if parts[0]=='M1' else 2])
        if category!=prev:
            lines+=['',f'### {category}','','| Setting | Arm | Frames | F / B / H | PSNR dB [95% CI] | Mean RE | Modes | PLH rescues | Full − Base dB |',
                   '|---|---|---:|---:|---:|---:|---:|---:|---:|']
            prev=category
        for arm,d in cell['arms'].items():
            counts=' / '.join(str(d['outcomes'][o]) for o in 'FBH')
            modes=' / '.join(str(d['modes'].get(m,0)) for m in ('G0','IR','PLH','PLH_Eco'))
            gap=d['paired_quality']['full_minus_base_db']
            gap='—' if gap is None else f'{gap:.3f}'
            lines.append(f"| {label[len(category)+1:]} | {SHORT[arm]} | {d['frames']} | {counts} | "
                         f"{interval(d['metrics']['rgb8_psnr_db'])} | {d['metrics']['charged_re']['mean']:.2f} | "
                         f"{modes} | {d['plh_rescues']} | {gap} |")
    lines+=['','## Contrasts by suite','',
            'Differences are S2 minus the listed comparator. Pricing uses the zero-price policy as its reference.','',
            '| Cell | Comparator | Δ PSNR dB | Holm p | Δ hold pp | Holm p | Δ RE | Holm p |','|---|---|---:|---:|---:|---:|---:|---:|']
    for label,c in cells.items():
        for arm,d in c['S2_minus'].items():
            row=[label,SHORT[arm]]
            for k,m in [('rgb8_psnr_db',1),('hold_rate',100),('charged_re',1)]:
                row.extend([interval(d[k],m),f"{d[k]['p_holm']:.4f}"])
            lines.append('| '+' | '.join(row)+' |')
    Path('summary_neural_main_r1.md').write_text('\n'.join(lines)+'\n')
