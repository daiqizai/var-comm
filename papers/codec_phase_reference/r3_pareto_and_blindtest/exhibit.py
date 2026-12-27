"""Generate the manuscript tables and figure directly from the audited artifact."""
from summarize import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

LABEL={U:'Uncorrected',S:'SingleSweep',B:'BottomFirst',F:'Flip2',R:'Revisit',RF:'RevisitFlip2',
       A:'AdaptiveAlarm',O:'Oracle CSI',PO:'Puncture oracle',ML:'Pilot ML',J:'PilotInit + Adam',
       H:'Hybrid sign',ZA:'AdaptiveAlarm',ZR:'RevisitFlip2'}
META={E:'Float32',Q6:'Log 6',Q8:'Log 8',FIX:'Train mean',CAL:'Self-calibrated'}

def plot(doc):
    data=doc['C2']['rows']
    style={PO:('#46464d','+','--'),ML:('#ac4400','s','-'),J:('#006aa1','o','-'),
           H:('#007656','^',':'),ZA:('#973961','D',''),ZR:('#412768','*','')}
    with mpl.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','svg.hashsalt':'phase3','axes.axisbelow':True}):
        fig,axes=plt.subplots(2,2,figsize=(8.2,5.9))
        fig.subplots_adjust(left=.095,right=.975,top=.82,bottom=.10,hspace=.40,wspace=.24)
        labels=['a   Frame failure at 45° (%)','b   All blocks within 10° (%)',
                'c   Fifth-percentile PSNR (dB)','d   Median latency (ms, log₁₀ scale)']
        for i,ax in enumerate(axes.flat):
            ax.set_title(labels[i],loc='left',fontweight='semibold',fontsize=10)
            ax.grid(axis='y',color='#dedee3',lw=.7)
            ax.set_xticks(range(len(KS)),KS)
            ax.set_xlim(-.45,len(KS)-.55)
            if i>=2:
                ax.set_xlabel('Pilots per quadrant')
            if i==3:
                ax.set_yscale('log')
            elif i==1:
                ax.set_ylim(-4,105)
            for j,(m,(color,marker,ls)) in enumerate(style.items()):
                xx=[]; yy=[]; ci_lo=[]; ci_hi=[]
                for x,k in enumerate(KS):
                    r=data.get(rowname(k,E,m))
                    if not r:
                        continue
                    u=r['all']
                    y=[u['frame_fail_ge45']*100,u['frame_all_lt10']*100,u['P5_PSNR'],r['latency_p50_ms']][i]
                    xx.append(x+(j-2.5)*.07); yy.append(y)
                    if i<2:
                        a,b=u[['failure_ci95','fine_ci95'][i]]
                        ci_lo.append(100*a); ci_hi.append(100*b)
                ax.plot(xx,yy,marker=marker,linestyle=ls,color=color,label=LABEL[m],lw=1.3,
                        ms=7 if m in (PO,ZR) else 4.5,mew=1.4 if m==PO else .8)
                if i<2:
                    ax.vlines(xx,ci_lo,ci_hi,colors=color,lw=1.05)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,
                   bbox_to_anchor=(.5,.991),frameon=False)
        for ext in ('png','svg'):
            fig.savefig('pareto.'+ext,dpi=220,facecolor='white')
        fig.savefig(C/'preview.png',dpi=115)
        plt.close(fig)
        put(dict(mpl=mpl.__version__,source=str(OUTPUT.name),width_in=8.2,height_in=5.9,
                 raster_dpi=220,used='C2, exact RMS, all 21 cells',interval='cluster percentile 95%'),
            'figure_manifest.json')

def p(v): return f'{100*v:.2f}'
def interval(q,scale=100):
    if scale==1:
        return "["+", ".join(f"{x:.4f}" for x in q)+"]"
    return '['+', '.join(f'{scale*x:.2f}' for x in q)+']'

def tables(doc):
    lines=[]
    def table(title,head,rows):
        lines.extend(['## '+title,'','| '+' | '.join(head.split('/'))+' |',
                      '|---|'+'---:|'*head.count('/')])
        for row in rows:
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    for part,title in [('C1','C1 main'),('stress','C1 stress at 1 dB'),('C2','C2 equal resources')]:
        data=doc[part]['rows']
        phase=[]; quality=[]; domain=[]; fine=[]; moments=[]; latency=[]; cost=[]
        for r in data.values():
            m,k=r['method'],r['K']
            if r['mode']!=E:
                continue
            name=LABEL[m] if part!='C2' else f'{k} · {LABEL[m]}'
            u=r['all']
            d=u['paired']['baseline']['failure']
            phase.append([name,u['frame_fail_count'],p(u['frame_fail_ge45'])+' '+interval(u['failure_ci95']),
                         p(d['diff'])+' '+interval(d['ci95']),p(u['frame_all_lt10']),p(u['block_ge135_halfturn']),
                         f"{u['rescued']} / {u['harmed']}"])
            v=u['variation']['psnr']
            quality.append([name,*[f'{u[j]:.3f}' for j in ('PSNR','P5_PSNR','LPIPS_Alex','DINOv2_cosine')],
                            f"{v['within_sd']:.3f}",f"{v['between_means_sd']:.3f}"])
            domain.append([name]+[p(a['frame_fail_ge45']) for a in
                          list(r['per_dataset'].values())+list(r['per_snr'].values())])
            fine.append([name]+[p(a["frame_all_lt10"]) for a in list(r["per_dataset"].values())+list(r["per_snr"].values())])
            if m not in (PO,O):
                moments.append([name]+[f"{a['tv_lower_bound']:.4f} / {a['K_2_unit_pilots']:.2f}"
                                        for a in u['witness_by_dB'].values()])
            t=doc['timings'][r['timing_key']]
            latency.append([name,f"{u['avg_coarse_scores']:.2f}",u['adam_steps'],
                f"{r['latency_p50_ms']:.2f}",f"{r['latency_p95_ms']:.2f}",
                f"{t['batch16']['mean_ms_per_frame']:.2f}",f"{r['throughput_fps']:.2f}",
                f"{t['batch1']['peak']['allocated_GiB']:.2f} / {t['batch16']['peak']['allocated_GiB']:.2f}"])
            if part=='C2':
                gap=u['paired']['matched_puncture_oracle']['PSNR']
                total=u['paired']['unpunctured_oracle']['PSNR']
                cost.append([name,f"{total['diff']-gap['diff']:.3f}",f"{gap['diff']:.3f}",
                             interval(gap['ci95'],1),f"{total['diff']:.3f}"])
        table(title+' phase recovery','Receiver/Failures/Fail % [95% CI]/Δ pp [95% CI]/Fine %/Half-turn %/Rescued ∕ harmed',phase)
        table(title+' image quality','Receiver/Mean dB/P5 dB/LPIPS ↓/DINO ↑/Within SD/Between SD',quality)
        if part!='stress':
            table(title+' failure rates (%)','Receiver/COCO/OpenImages/4 dB/7 dB/10 dB',domain)
            table(title+' all blocks within 10° (%)','Receiver/COCO/OpenImages/4 dB/7 dB/10 dB',fine)
        table(title+' TV lower bound and K₂','Receiver/'+('1 dB' if part=='stress' else '4 dB/7 dB/10 dB'),moments)
        if part!='stress':
            table(title+' receiver cost','Receiver/Scores/Steps/P50 ms/P95 ms/B16 ms per frame/B16 fps/Peak GiB 1 ∕ 16',latency)
        if cost:
            table('C2 paired PSNR decomposition (dB)','Receiver/Puncture/Synchronization/Sync 95% CI/Total',cost)
    audit=[]
    for k,m in [(0,ZR),(2,ML),(2,J)]:
        for mode in BITS:
            r=doc['C2']['rows'][rowname(k,mode,m)]
            u=r['all']
            delta=u['paired'].get('exact_rms',{}).get('PSNR',dict(diff=0,ci95=[0,0]))
            audit.append([f'{k} · {LABEL[m]}',META[mode],BITS[mode],p(u['frame_fail_ge45']),p(u['frame_all_lt10']),
                f"{u['PSNR']:.3f}",f"{u['P5_PSNR']:.3f}",f"{delta['diff']:.3f} "+interval(delta['ci95'],1),
                f"{u['RMS_MAE']:.4f}",f"{r['latency_p50_ms']:.2f}"])
    table('C2 RMS audit','Receiver/RMS/Bits/Fail %/Fine %/Mean dB/P5 dB/Δ dB vs float [95% CI]/RMS MAE/P50 ms',audit)
    return '\n'.join(lines)
if __name__=='__main__':
    doc=json.loads(OUTPUT.read_text())
    plot(doc)
    (C/'tables.md').write_text(tables(doc))
