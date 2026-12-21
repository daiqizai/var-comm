from plan import *
import numpy as np

def notes(tabs):
    lines=['## Static and stress sweeps','',
           'Each row gives mean RGB PSNR in dB, hold percentage and mean charged RE, in that order. All sweeps use 30 Xiph clips and seed 0.','']
    for key,arms in [('AWGN',[A2,G,A3,F,S]),('Stress',[A2,M,S]),('Shadow price',[S]),('Grant',[A2,A3,S])]:
        lines += ['### '+key,'','| Condition | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)]
        for l,d in tabs.items():
            if not {'AWGN':l.startswith('xiph30/AWGN'),'Stress':l.startswith(('speed/','K1/','MIMO/')),
                    'Shadow price':l.startswith('price/'),'Grant':l.startswith('grant/')}[key]:continue
            def fmt(a):
                row=d[a]['all']
                return f"{row['psnr']:.3f} / {row['hold_pct']:.2f} / {row['mean_re']:.1f}"
            lines.append('| '+l+' | '+' | '.join(map(fmt,arms))+' |')
        lines.append('')
    lines += ['## PUCCH and digest audit','',
              'Each row covers 3,600 frames. Rejection counts include missing references. The two feedback probabilities are NACK to ACK and ACK to NACK.','',
              '| Regime | Bits | Flip % | Rejects | Invalid rANS | Silent drift | Holds | RGB dB |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for l,d in tabs.items():
        if not l.startswith('feedback/'):continue
        _,r,b,p=l.split('/')
        v=d[S]['counts']
        lines.append(f"| {r} | {b} | {float(p)*100:g} / {int(float(p)>0)} | {v['guard_rejects']} | {v['invalid_rans_terminations']} | {v['silent_drift_frames']} | {v['holds']} | {d[S]['all']['psnr']:.3f} |")
    lines+=['','## DAVIS tail check','','The window spans t = 4 through 13. Each arm uses the same peak as its all-frame run.','',
            '| Regime | Arm | Mean dB | P10 dB | Hold % | RE |','|---|---|---:|---:|---:|---:|']
    for r in (T,B):
        for a,v in tabs[V+'/'+r].items():
            m=v['tail']
            lines.append(f"| {r} | {a} | {m['psnr']:.3f} | {m['p10_psnr']:.3f} | {m['hold_pct']:.2f} | {m['mean_re']:.2f} |")
    lines+=['','## HD720 filmstrips','',
            'The [long freeze](filmstrip_hd720/filmstrip.png) and [RV2 example](filmstrip_hd720/rv2/filmstrip.png) show the ground truth, H.265 with RPS, matched A3 and S2. Both include full-resolution PNGs and source-selected crops. The second window was chosen to illustrate successful rescue. Neither window estimates frequency.','']
    return lines

def headline(stats):
    fam=stats['families']['xiph30/all']['endpoints']
    def row(k,sign):
        v=fam[k].values()
        fav=sum(sign*q['delta']>0 for q in v)
        sig=sum(sign*q['delta']>0 and q['reject_05'] for q in v)
        adverse=sum(sign*q['delta']<0 and q['reject_05'] for q in v)
        q=[z['delta'] for z in v]
        return f"{fav}/7 | {sig}/7 | {adverse}/7 | {min(q):+.3f} to {max(q):+.3f}"
    return ['## Primary endpoints','','The matched A3 arm spent at least as many REs per frame as S2 on average in each full regime. Significance counts use the two-sided exact paired test after Holm adjustment at 0.05.','',
            '| Endpoint | Favors S2 | Significant for S2 | Significant for A3 | S2 minus A3 range |','|---|---:|---:|---:|---:|',
            '| Hold (pp) | '+row('hold_pct',-1)+' |','| P10 (dB) | '+row('p10_psnr',1)+' |','| Mean (dB) | '+row('psnr',1)+' |','']
