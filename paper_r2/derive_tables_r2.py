"""Rebuild all manuscript tables from immutable copies of R2 exports."""
import json, math, os
from pathlib import Path
from statistics import mean
from scipy.interpolate import PchipInterpolator

os.chdir(Path(__file__).resolve().parent)
def load(name):
    return json.loads(Path('data',name+'_r2.json').read_bytes())

p=load('results_pareto')
g=p['groups']
s=load('stats_pareto')['comparisons']
conv=load('results_conv')
w=load('prog_codec_audit')
F,P,M,A,C='S2_PLH_Frozen','S2_PLH','A3_Matched_Frozen','A3_Matched','B3_H265_OLLA_RPS'
TA,SB='TDLA_30kmh_8dB','StochBlockage_10dB'
assert not p['capacity_violations'] and not p['charge_violations']
assert len({r['sha256_rgb'] for r in load('corpus_manifest')['sequences']})==132
def regime(key):
    return key.replace('TDLA_30kmh_', 'A').replace('TDLC_','C').replace('kmh_8dB','').replace('StochBlockage_', 'B').replace('AWGN_','W').replace('dB','')
def stat(a,b,suite,ep):
    return s[a+'_vs_'+b][suite+'/all']['endpoints'][ep]
regs=list(stat(F,M,'xiph30','psnr'))
def row(*xs):
    return ' & '.join(map(str,xs))+r' \\'
def panel(name,title,headers,rows):
    head=headers.split('|')
    assert all(r.count('&')==len(head)-1 for r in rows)
    Path('data',name+'.tsv').write_text('\t'.join(head)+'\n'+'\n'.join(r[:-3].replace(' & ','\t') for r in rows)+'\n')
    if name=='wire': rows=rows[::4]
    if name=='external': rows=[r for r in rows if 'A2 OLLA' not in r and ' & A3 ' not in r]
    if name=='external_ci': rows=rows[1::2]
    if name=='price': rows=rows[:5]
    if name=='emp': rows=[r for r in rows if r.startswith(('X A','X C','X B','X W9'))]
    Path('rows_' +name+'.tex').write_text('\n'.join(rows)+'\n')
    return r'''\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'''+ 'r'*(len(head)-1)+r'''@{}}
\toprule
\multicolumn{'''+str(len(head))+r'''}{l}{\textit{'''+title+r'''}}\\
'''+row(*head)+r'''\midrule
\rawinput rows_'''+name+r'''.tex
\bottomrule
\end{tabular*}'''
def table(key,caption,note,*panels):
    Path('table_'+key+'.tex').write_text(r'''\begin{table*}[tp]
\caption{'''+caption+r'''}\label{tab:'''+key+r'''}\tabstart
'''+ '\n'.join(panels)+r'''
\tnote{'''+note+r'''}
\end{table*}
''')
def bd(x,y,metric):
    # Equal clip means are already computed at each QP in the exports.
    curves=[]
    for z in (x,y):
        pairs=sorted((r[metric],math.log(r['bpp'])) for r in z)
        assert all(a[1]<b[1] for a,b in zip(pairs,pairs[1:]))
        curves.append(PchipInterpolator(*zip(*pairs)))
    a,b=curves
    lo,hi=max(a.x[0],b.x[0]),min(a.x[-1],b.x[-1])
    assert hi>lo
    return 100*math.expm1((a.integrate(lo,hi)-b.integrate(lo,hi))/(hi-lo))
nc=load('source_rd_neural')['curves']
cc=load('source_rd_conv')['curves']
src=[]
for suite,lab in [('xiph30','Xiph120'),('hd720','HD720')]:
    d=nc[suite+'/all']|cc[suite]
    for key,name in zip(['DCVC-RT_Monolithic','DCVC-RT_Progressive_Full','DCVC-RT_Progressive_BaseMAP','DCVC-RT-Prog_Progressive_Full','DCVC-RT-Prog_Progressive_Base'],['Mono','Frozen full','BaseMAP','Prog full','Prog base']):
        point=next(r for r in d[key] if r['qp']==32)
        src.append(row(lab,name,'%.4f'%point['bpp'],'%.2f'%point['psnr_rgb'],*['%+.2f'%bd(d[key],d[anchor],metric) for anchor in ('VVC_vvenc_medium_ldp','x265_veryslow_zl') for metric in ('psnr_y','psnr_yuv611','psnr_rgb')]))
wire=[]
for key,name in [('lca','LCA'),('prog','Prog')]:
    for sample,label in [('all','All'),('I1','I1'),('P','P'),('P_0',r'P at $1\times$')]:
        z=w['metrics'][sample]
        v=(w['stratified_bd_vs_frozen'] if sample=='all' else z['bd_vs_frozen'])[key]
        wire.append(row(name,label,*['%.3f'%z['means'][key][f] for f in ['base','full','L']],*['%+.3f'%v[l][f] for l in ('base','full') for f in ('bd_rate_pct','bd_psnr_db')]))
tim=[]
for r in load('timing')['rows']:
    if r['profile']!='cpu_nchw':
        tim.append(row(r['kind'],'A800 FP32' if r['profile']=='native_fp32' else 'Xeon canonical',*['%.2f'%r[k]['mean_ms'] for k in ('prior','encode','decode','base_map','base_lca')]))
table('source','Compression, partial reconstruction and endpoint cost',
r'A uses closed prediction loops. Columns V and H give BD-rate (\%) relative to VVEnc medium LDP and x265 veryslow. YUV weights are 6:1:1. B holds the parent fixed within each coding decision and integrates total split bytes against RGB quality relative to frozen completion. All denotes stratified BD averages. C gives synchronized means over 30 calls with a cached parent tag.',
panel('source','A. Error-free coding at QP 32 and BD-rate across six QPs','Suite|Path|bpp|RGB|V-Y|V-YUV|V-RGB|H-Y|H-YUV|H-RGB',src),
panel('wire','B. DAVIS calibration packets, mean dB and log loss followed by BD changes','Model|Cut|Base|Full|$L$|Base (\%)|Base (dB)|Full (\%)|Full (dB)',wire),
panel('timing',r'C. Endpoint latency in ms at $256\times256$, QP 32, batch one','Frame|Execution|Prior|Encode|Full RX|BaseMAP RX|LCA RX',tim))
def pair(d,a,scope='all',fields=('psnr','hold_pct')):
    return '/'.join('%.2f'%d[a][scope][k] for k in fields)
def prob(z):
    return ('$%.2f'% (z*10**(-math.floor(math.log10(z))))+r'\times10^{'+str(math.floor(math.log10(z)))+'}$') if z<.001 else '%.4f'%z
def effect(q,r,ep='hold_pct',suite='xiph30'):
    return stat(q,M if q==F else A,suite,ep)[r]
def interval(z):
    return '[%+.2f, %+.2f]'%tuple(z['bootstrap95'])
def diff(d,a,b,key):
    return d[a]['all'][key]-d[b]['all'][key]
def metricrow(name,d):
    return row(name,*['%.4f/%.4f'%(d[a]['all']['ms_ssim'],d[a]['all']['lpips']) for a in (C,M,F,P)],*['%.2f'%d[a]['all']['max_freeze'] for a in (C,M,F,P)])
wide=[];effects=[];metrics=[];baselines=[]
for r in regs:
    d=g['xiph30/'+r]
    for a,b in [(F,M),(P,A)]:
        assert diff(d,b,a,'mean_re')>=-1e-6
        assert abs(diff(d,a,b,'hold_pct')-effect(a,r)['delta'])<1e-8
    wide.append(row(regime(r),*[pair(d,a) for a in [C,'A3',M,F,A,P]],*['%.0f/%.0f'%(d[a]['all']['mean_re'],d[b]['all']['mean_re']) for a,b in [(F,M),(P,A)]]))
    z=effect(F,r);u=effect(P,r);v=effect(F,r,'psnr')
    effects.append(row(regime(r),'%+.3f'%v['delta'],interval(v),'%+.2f'%z['delta'],interval(z),prob(z['holm_p']),'%+.2f'%u['delta'],interval(u),prob(u['holm_p'])))
    metrics.append(metricrow(regime(r),d))
    b=[pt['mean'] for pt in conv['points'] if pt['condition']['split']=='xiph30' and pt['condition']['regime']==r]
    baselines.append(row(regime(r),*['%.2f'%v['rgb_psnr_db'] for v in b],*['%.2f'%d[a]['all']['psnr'] for a in ['A1_Unguarded','A2_OLLA','A2_FBL','PLH_NoRescue','Oracle']],*['%.2f'%d[a]['all']['p10_psnr'] for a in [C,M,F,P]]))
mh='Link|B3|IR-F|Frozen|Prog|B3|IR-F|Frozen|Prog'
table('wide','Xiph120 delivery under fading and blockage at 1,024 nominal REs',
r'IR-F and IR-P denote A3-Matched for Frozen and Prog. F/M and P/M give actual mean charges for each policy and its match. A and C denote TDL profiles with SNR and speed, respectively. B denotes blockage at the indicated SNR. In C, O and FBL designate A2 policies, NR denotes NoRescue and Or denotes Oracle. B6 uses seed zero. Other entries average three seeds.',
panel('wide','A. Mean RGB PSNR (dB) / held frames (\%) and charged REs per frame','Link|B3|A3|IR-F|Frozen|IR-P|Prog|F/M|P/M',wide),
panel('effects','B. Paired differences against respective matches with 95\% bootstrap intervals and adjusted hold probabilities','Link|F dB|95\% CI|F pp|95\% CI|$p_H$|P pp|95\% CI|$p_H$',effects),
panel('baselines','C. Mean RGB PSNR of controls followed by within-run tenth percentiles (dB)','Link|B2|B3|B4|B5|B6|A1|O|FBL|NR|Or|B3|IR-F|F|P',baselines),
panel('metrics','D. MS-SSIM / LPIPS followed by mean maximum freeze length in frames',mh,metrics))
grants=[];prices=[];emp=[]
for key,d in g.items():
    if key.startswith('grant/'):
        _,r,peak=key.split('/')
        grants.append(row(regime(r),peak,*[pair(d,a) for a in [C,'A2_OLLA','A3',F,P]],*['%.1f'%d[a]['all']['mean_re'] for a in ['A3',F,P]]))
    if key.startswith('price/'):
        _,r,price=key.split('/')
        prices.append(row(regime(r),price,*['%.2f'%d[F]['all'][a] for a in ['psnr','p10_psnr','hold_pct','max_freeze','mean_re','split_pct','base_pct']]))
th=load('theorem1_frozen_vs_prog')['comparisons']
tf,tp=[th[a+'_vs_'+b]['cells'] for a,b in [(F,M),(P,A)]]
for key,z in tf.items():
    suite,r=key.split('/')
    a,b=z['all'],tp[key]['all']
    assert abs(a['h_comparator']-a['h']-a['b']*z['L_over_A']-a['delta_thm'])<1e-10
    emp.append(row(suite[0].upper()+' '+regime(r),*['%.2f'%(100*a[k]) for k in ['h_comparator','h','b']],'%.3f'%z['L_over_A'],*['%+.3f'%val for u in (a,b) for val in [100*u['delta_thm'],u['delta_hold_pp'],u['tx_full_psnr_gap'],u['delta_psnr']]]))
table('sweep','Grant and price sweeps with an empirical test of the distortion price',
r'A and B use Xiph seed zero. W denotes AWGN at the indicated SNR. In C, X denotes Xiph120. First four numeric columns describe Frozen. Each four-column block reports the margin against its matched IR arm in pp, observed hold difference in pp, transmitter full gap and displayed difference in dB. Positive margin predicts a negative hold difference and a positive displayed difference under common costs.',
panel('grant',r'A. Mean RGB PSNR / hold percentage and actual charges by peak grant','Link|Peak|B3|A2 OLLA|A3|Frozen|Prog|A3 RE|F RE|P RE',grants),
panel('price',r'B. Frozen at positive and zero resource prices, nominal grant of 1,024 REs',r'Link|$\lambda_{\rm RE}$|Mean|P10|Hold (\%)|Max freeze|RE|Split (\%)|Base (\%)',prices),
panel('emp',r'C. Selected cells from the all-frame empirical test, Frozen followed by Prog',r'Cell|$100h_{\rm IR}$|$100h$|$100b$|$L/A$|Margin|Hold|Full|Display|Margin|Hold|Full|Display',emp))
hw=[];fb=[];div=[]
hwdata=load('cross_hardware')['results']
for r in hwdata[:4]:
    names={'tf32':'A800 TF32','fp32':'A800 FP32','cpu':'Xeon'}
    entries=[]
    for mode in ('float','boundary','canonical'):
        z=next(q['summary'] for q in hwdata if (q['mode'],q['tx'],q['rx'])==(mode,r['tx'],r['rx']))
        entries.extend([z['counts'].get('InvalidTermination',0),z['counts'].get('silent',0),'%.4f'%z['loss_db']])
    hw.append(row(names[r['tx']],names[r['rx']],*entries))
for bits in (0,4,8,16):
    zz=[d[F] for k,d in g.items() if k.startswith('feedback/') and int(k.split('/')[2])==bits]
    assert len(zz)==8
    fb.append(row(bits,sum(z['frames'] for z in zz),*[sum(z['counts'][f] for z in zz) for f in ['guard_rejects','invalid_rans_terminations','silent_drift_frames','holds']],*['%.3f'%mean(z['all'][j] for z in zz) for j in ('hold_pct','psnr')]))
for r in [TA,SB]:
    d=g['MIMO/'+r]
    for a in (M,F):
        div.append(row(regime(r),'IR-F' if a==M else 'Frozen',d[a]['peak'],*['%.2f'%d[a]['all'][j] for j in ['mean_re','psnr','p10_psnr','hold_pct','max_freeze']]))
table('guard','Hardware replay, feedback errors and reduced receive diversity',
r'A counts invalid entropy terminations and unequal states after valid termination. Loss is sender minus displayed RGB PSNR. B pools both channels and four feedback settings at each width, including clean controls. Rejects include absent parents. C uses clean feedback and seed zero.',
panel('hardware','A. Full streams, 840 checks per pair and profile. Native, Q4.12 only and canonical, respectively','Encoder|Decoder|Invalid|Silent|Loss|Invalid|Silent|Loss|Invalid|Silent|Loss',hw),
panel('feedback','B. Parent selection with asymmetric feedback errors on Xiph120 (Frozen)','Bits|Frames|Rejects|Invalid|Silent|Holds|Hold (\%)|Mean (dB)',fb),
panel('diversity',r'C. Rank two with $8\times2$ antennas','Link|Policy|Peak|RE|Mean (dB)|P10 (dB)|Hold (\%)|Max freeze',div))
ext=[];tail=[];infer=[]
for suite,lab in [('davis30','D'),('hd720','H')]:
    for r in [TA,SB]:
        d=g[suite+'/'+r]
        for a,name in [(C,'B3'),('A2_OLLA','A2 OLLA'),('A3','A3'),(M,'IR-F'),(F,'Frozen'),(A,'IR-P'),(P,'Prog')]:
            z=d[a]['all']
            ext.append(row(lab+' '+regime(r),name,*['%.2f'%z[j] for j in ['psnr','p10_psnr','hold_pct','max_freeze','mean_re']],*['%.4f'%z[j] for j in ['ms_ssim','lpips']]))
            if lab=='D' and a in (F,P,M,A):
                tail.append(row(regime(r),name,*[pair(d,a,i) for i in ['all','p_only','tail']],*['%.4f/%.4f'%(d[a][i]['ms_ssim'],d[a][i]['lpips']) for i in ['p_only','tail']]))
        for a in [F,P]:
            z=effect(a,r,suite=suite);u=effect(a,r,'psnr',suite)
            infer.append(row(lab+' '+regime(r),'Frozen' if a==F else 'Prog','%+.3f'%u['delta'],interval(u),prob(u['holm_p']),'%+.3f'%z['delta'],interval(z),prob(z['holm_p'])))
table('external','External delivery, cold start and native resolution',
r'D and H identify DAVIS and HD720. The two DAVIS restrictions retain later refreshes. Each contrast uses the peak selected for the all-frame cohort. Intervals resample paired clips and seeds.',
panel('external','A. All frames under fading and blockage','Cell|Policy|Mean (dB)|P10 (dB)|Hold (\%)|Max freeze|RE|MS-SSIM|LPIPS',ext),
panel('tail','B. DAVIS mean RGB PSNR / hold percentage followed by MS-SSIM / LPIPS',r'Link|Policy|All|$t\ge1$|$t\ge4$|$t\ge1$|$t\ge4$',tail),
panel('external_ci','C. Prog contrasts with respective matched IR arms',r'Cell|Policy|Mean (dB)|95\% CI|$p_H$|Hold (pp)|95\% CI|$p_H$',infer))

# Full cohort estimates for readers who want the arms omitted in print.
import csv
with open('data/cohorts.csv','w',newline='') as fp:
    out=csv.writer(fp)
    fields=['psnr','p10_psnr','hold_pct','max_freeze','mean_re','ms_ssim','lpips']
    out.writerow(['cohort','arm','window','peak',*fields])
    for key,d in g.items():
        for arm,v in d.items():
            for window in ('all','p_only','tail','heldout_20'):
                if window in v:
                    out.writerow([key,arm,window,v['peak'],*[v[window].get(j) for j in fields]])
    for v in conv['points']:
        cfg,z=v['condition'],v['mean']
        if not cfg['arm'].startswith(('B3','B6')):
            out.writerow([cfg['split']+'/'+cfg['regime'],cfg['arm'],'all',cfg['n_re'],
                         z['rgb_psnr_db'],z['p10_psnr_db'],100*z['hold_rate'],z['max_freeze_streak'],
                         z['charged_re_mean'],z['ms_ssim'],z['lpips_alex']])
