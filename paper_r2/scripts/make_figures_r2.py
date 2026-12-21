"""CPU-only R2 figures. Run with python -B scripts/make_figures_r2.py [1 ... 6]."""
import sys, os, json, re, hashlib, io, warnings
from pathlib import Path
from functools import lru_cache
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
CACHE=ROOT/'.cache'
CACHE.mkdir(exist_ok=True)
BASE=ROOT.parents[1]
PY=BASE/'var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python'
deps=[BASE/'dualcodec_mimo_semvideo_paper_jsac_20261215/.deps',BASE/'analysis/dir2_causal_video_binning_20261207/runtime/extra']
env=dict(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
         TMPDIR=str(CACHE),XDG_CACHE_HOME=str(CACHE),MPLCONFIGDIR=str(CACHE/'mpl'),PYTHONPATH=os.pathsep.join(map(str,deps)))
if Path(sys.executable)!=PY or any(os.environ.get(k)!=v for k,v in env.items()):
    os.environ.update(env)
    os.execv(PY,[str(PY),'-B',*sys.argv])
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,FancyArrowPatch,Patch
from matplotlib.ticker import MaxNLocator,NullLocator
import numpy as np
from scipy.stats import spearmanr
from PIL import Image
warnings.filterwarnings('error',message='Glyph .*missing.*')
INK='#1B2D3D'; MUT='#465D71'; N='#0B4F6C'; O='#D95F02'; T='#2A9D8F'; V='#7570B3'
B='#4D4D4D'; W='#A6761D'; R='#C1121F'; PALE='#E7F2F6'; GRID='#95AABB'
F='S2_PLH_Frozen';P='S2_PLH';M='A3_Matched_Frozen';A='A3_Matched';U='A1_Unguarded';C='B3_H265_OLLA_RPS'
TA='TDLA_30kmh_8dB';SB='StochBlockage_10dB';TC='TDLC_60kmh_8dB'
pairs=[(F,M),(P,A)]
suites=['xiph30','davis30','hd720']
specs=[('fig1_sync_and_phase',3.1),('fig2_rd_and_theorem_bridge',2.9),
       ('fig3_72clip_pareto_and_mechanism',4.2),('fig4_dynamics_and_kalman',3.3),
       ('fig5_guard_and_mimo_stress',2.9),('fig6_hd720_temporal_filmstrip',4.5)]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'xtick.labelsize':6.6,'ytick.labelsize':6.6,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'legend.frameon':False,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'PLH-R2','text.color':INK,'axes.labelcolor':INK,
    'axes.edgecolor':MUT,'xtick.color':INK,'ytick.color':INK,'axes.axisbelow':True,'axes.labelpad':2,
    'image.composite_image':False,'savefig.facecolor':'white','lines.solid_capstyle':'round'})
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
sources=set()
def src(path):
    sources.add(path)
    return path
@lru_cache(None)
def read(path):return json.loads(path.read_bytes())
def data(name):return read(src(next(ROOT.parent.glob('*_r2/'+name+'_r2.json'))))
def pareto():return data('results_pareto')
def groups():return pareto()['groups']
def count(s):return data('corpus_manifest')['counts'][s]
def snr(reg):
    return int(reg.split('_')[-1].removesuffix('dB'))
def speed(reg):
    return int(reg.split('_')[1].removesuffix('kmh'))
def series(prefix):
    return sorted((float(k.split('/')[-1]),v) for k,v in groups().items() if k.startswith(prefix))
def contrast(name,a,b):return data(name)['comparisons'][a+'_vs_'+b]
def col(rows,k):return np.array([r[k] for r in rows])
def num(s):return str(s).replace('-','−')
# Layout units are printer points measured from the upper left corner.
def xy(x,y):return x/width,1-y/height
def label(x,y,s,size=7,c=INK,bold=False,ha='center',**kw):
    return fig.text(*xy(x,y),s,va='center',ha=ha,color=c,fontsize=size,weight='bold' if bold else 'normal',**kw)
def title(x,s,y=9):label(x,y,s,8.45,INK,True)
def box(x,y,w,h,c,edge='none',lw=.55,z=-1):
    fig.add_artist(Rectangle(xy(x,y+h),w/width,h/height,facecolor=c,edgecolor=edge,lw=lw,transform=fig.transFigure,zorder=z))
def arrow(x,y,X,Y):
    fig.add_artist(FancyArrowPatch(xy(x,y),xy(X,Y),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=7,color=MUT,lw=.85,shrinkA=0,shrinkB=0))
def ax(x,y,w,h,yl='',grid='y'):
    a=fig.add_axes([*xy(x,y+h),w/width,h/height])
    a.tick_params(length=2.3,pad=2,width=.6)
    a.margins(y=.095)
    if grid:a.grid(axis=grid,color=GRID,alpha=.25,lw=.55)
    if yl:a.set_ylabel(yl)
    a.yaxis.set_major_locator(MaxNLocator(4))
    return a
styles={F:(N,'o','-'),P:(O,'D','-'),M:(T,'s','--'),C:(B,'v','--'),U:(R,'x',':'),
        'vvc':(W,'^',':'),'base':(N,'s','--'),'progbase':(O,'^','--'),'price':(V,'D','-.'),'r1':(B,'X','')}
def pen(k,**kw):
    c,m,l=styles[k]
    return dict(dict(color=c,marker=m,ls=l,lw=1.12,ms=3.35,mew=.8,mfc=c if k in (F,P,U,'r1') else 'white'),**kw)
def plot(a,k,x,y,**kw):
    assert np.isfinite([x,y]).all()
    return a.plot(x,y,**pen(k,**kw))[0]
def legend(x,y,items,n=None,size=6.75,spacing=1.1):
    handles=[Line2D([],[],**pen(k)) if isinstance(k,str) else k for k,_ in items]
    fig.legend(handles,[s for _,s in items],loc='center',bbox_to_anchor=xy(x,y),ncols=n or len(items),
               handlelength=1.75,handletextpad=.42,borderpad=0,columnspacing=spacing,fontsize=size,labelspacing=.5)
def band(c):return Patch(fc=c,ec='none')
def fig1():
    d=data('cross_hardware');part=data('partial');wire=data('prog_codec_audit')['wire']['summary']
    pro=data('protocol_proof');ctl=data('controller_audit')
    assert 'two RX slots' in pro['invariant'] and ctl['link_checks']['split_ack_detail']
    bits=max(int(k.split('/')[2]) for k in groups() if k.startswith('feedback/'))
    header=re.search(r'(\d+)-byte headers',data('source_rd_neural')['protocol'])[1]
    title(77,'(a)  S²-PLH architecture')
    for y,h,hdr,desc in [(23,24,'Two-slot reference ring','Q4.12  ·  current and previous'),
                          (57,26,f'Pre-decode guard  ·  {header} B',f'1-bit sequence  +  CRC-{bits}'),
                          (93,28,'Canonical entropy prior',r'Checkerboard base  $(z_t,\,y_{t,0})$')]:
        box(8,y,138,h,PALE,'#A7C9D5')
        label(77,y+7.5,hdr,7.45,N,True);label(77,y+h-6.8,desc,7)
        arrow(77,y+h+1,77,y+h+9)
    box(17,131,120,19,N);label(77,140.5,'1-bit HARQ feedback',7.4,'white',True)
    for x,s,a,b,c in [(40,'NACK','LDPC RV2','Parity rescue',N),(114,'ACK',r'$y_{t,1}$','Detail refinement','#166F66')]:
        arrow(x,151,x,162);box(x-34,164,68,49,'#F2F6F8',c)
        label(x,174,s,7,c,True);label(x,189,a,7.4,c,True);label(x,204,b,6.8)
    title(247,'(b)  A800 GPU ↔ Intel Xeon CPU')
    sets={(r['tx'],r['rx'],r['mode']):r['summary'] for r in d['results']}
    native=[r for (t,u,m),r in sets.items() if m=='float']
    n=sum(r['frames'] for r in native)
    label(247,23,f'{n:,} frames per profile  ·  bars show outcomes',6.8)
    legend(247,36,[(band(R),'rANS error'),(band('#E5AF45'),'Silent drift'),(band(N),'Exact')],size=6.55)
    a=ax(215,46,115,105,grid=None);a.set_axis_off()
    for j,(t,u) in enumerate([('tf32','cpu'),('fp32','cpu'),('tf32','fp32'),('cpu','tf32')]):
        cpu=lambda v:'Xeon' if v=='cpu' else v.upper()
        a.text(-.04,j*4+1,cpu(t)+' → '+cpu(u),ha='right',va='center',transform=a.get_yaxis_transform(),fontsize=6.5)
        for i,m in enumerate(['float','boundary','canonical']):
            v=sets[t,u,m];left=0
            for key,c in zip(['InvalidTermination','silent','exact'],[R,'#E5AF45',N]):
                q=v['counts'].get(key,0)
                if q:a.barh(j*4+i,q,left=left,height=.81,color=c,lw=0)
                left+=q
            assert left==v['frames']
    a.set(xlim=(0,native[0]['frames']),ylim=(14.6,-.6))
    label(246,159,'Profiles from top to bottom',6.55,MUT)
    label(246,169,'Native FP32  /  Q4.12 only  /  Canonical',6.7,INK,True)
    gop=1-sum(r['first_failure'].get('None',0) for r in native)/sum(sum(r['first_failure'].values()) for r in native)
    losses=col(native,'loss_db')
    label(246,181,f'Native  {gop:.0%} GOP failure, −{losses.min():.1f} to −{losses.max():.1f} dB',6.55)
    s=[sets['fp32','cpu',m]['counts'] for m in ('float','boundary')]
    label(246,191,'FP32 → Xeon errors / drifts   '+' vs '.join(f"{v['InvalidTermination']}/{v['silent']}" for v in s),6.45)
    canon=[r for (t,u,m),r in sets.items() if m=='canonical']
    total=n+part['frames']+sum(r['exact'] for r in wire.values())
    assert part['exact']==part['frames'] and all(r['counts']['exact']==r['frames'] for r in canon)
    err=sum(r['invalid_terminations']+r['silent_drift'] for r in wire.values())
    box(157,199,178,21,PALE)
    label(246,205,f"Canonical  {max(col(canon,'state_loss_db')):.2f} dB state loss",6.7,N,True)
    label(246,214,f'{err} errors or drifts in {total:,} combined checks',6.55,N)
    title(429,'(c)  Theorem 1 phase boundary')
    grid=data('theorem1_phase')['grid'];p=grid['points']
    label(429,23,f"Continuous payload  ·  {grid['N']:,.0f} data RE",6.9)
    a=ax(372,44,133,88,'SINR spread σ (dB)',None)
    for flag,c in [(True,'#66B7AA'),(False,'#DCE4EA')]:
        z=[r for r in p if r['dominates']==flag]
        a.scatter(col(z,'mu'),col(z,'sigma'),s=5.6,c=c,marker='s',lw=0)
    x,y=zip(*[(r['mu'],min(r['dominates'])) for r in grid['summary'] if r['dominates']])
    assert np.all(np.diff(y)>=0)
    a.plot(x,y,color=N,lw=1.45);a.set(xticks=np.arange(0,19,3),yticks=[0,2,4,6],xlabel='Mean SINR μ (dB)')
    legend(429,35,[(band('#66B7AA'),f"PLH wins {sum(col(p,'dominates'))}/{len(p)}"),(Line2D([],[],color=N),r'$\sigma_{\mathrm{crit}}(\mu)$')])
    cal=data('ppv_len_cal');f=cal['original']['all'];b=cal['pooled']['all']['width_fit']
    label(429,165,'AWGN length and dispersion fit',7.25,N,True)
    label(429,177,f"{cal['trials']:,} trials  ·  pooled R² = {b['r2']:.3f}")
    label(429,189,f"Original grid  ·  R² = {f['width_fit']['r2']:.3f}")
    label(429,202,'Original-grid log₁₀ RMSE',6.7,MUT)
    label(429,213,f"R1 fixed  {f['fixed']['log10_rmse']:.3f}   →   fit  {f['width_fit']['log10_rmse']:.3f}",7.2,N,True)
def fig2():
    title(86,'(a)  Error-free source R–D')
    d=data('source_rd_neural')['curves'];conv=data('source_rd_conv')['curves']
    models=['DCVC-RT_Progressive_Full','DCVC-RT_Progressive_BaseMAP','DCVC-RT-Prog_Progressive_Full','DCVC-RT-Prog_Progressive_Base','VVC_vvenc_medium_ldp','x265_veryslow_zl']
    keys=[F,'base',P,'progbase','vvc',C]
    legend(86,34,list(zip(keys,['DCVC-RT full','RT BaseMAP','Prog full','Prog base','H.266 VVEnc LDP','H.265 x265 veryslow'])),2,6.4)
    for j,s in enumerate(['xiph30','hd720']):
        y=64+63*j
        label(94,y-8,['Xiph120','HD720'][j]+f'  ·  {count(s)} clips',6.75,MUT,True)
        a=ax(32,y,130,44,'Y-PSNR (dB)')
        for k,m in zip(keys,models):
            z=(d[s+'/all']|conv[s])[m]
            plot(a,k,col(z,'bpp'),col(z,'psnr_y'),ms=2.6,lw=1)
        a.set_xscale('log');a.set(xlim=(.0025,.8),xticks=[.005,.02,.1,.5],xticklabels=['0.005','0.02','0.1','0.5'])
        a.xaxis.set_minor_locator(NullLocator());a.yaxis.set_major_locator(MaxNLocator(3))
        if j:a.set_xlabel('Source rate (bits/pixel)')
        else:a.tick_params(labelbottom=False)
    label(86,201,'DCVC-RT-Prog  ·  VVEnc medium preset',6.6,MUT)
    title(261,'(b)  Wireless R–D and pricing')
    label(261,23,f'TDL-A  ·  {speed(TA)} km/h  ·  {snr(TA)} dB  ·  {count("xiph30")} clips',6.95)
    legend(261,40,[(F,'S²-PLH'),(C,'B3 H.265 + RPS'),(M,'A3'),('price','S²-PLH priced')],2,6.6)
    a=ax(201,57,130,89,'RGB PSNR (dB)')
    grant=series('grant/'+TA+'/');pr=series('price/'+TA+'/')
    for k,rows in [(C,grant),(M,grant),(F,grant),('price',pr)]:
        z=[v[F if k=='price' else 'A3' if k==M else k]['all'] for _,v in rows]
        plot(a,k,col(z,'mean_re'),col(z,'psnr'),ms=4.8 if k==M else 2.9)
    ticks=[g for g,_ in grant if np.log2(g).is_integer()]
    a.set_xscale('log',base=2);a.set(xticks=ticks,xticklabels=[f'{g:,.0f}' for g in ticks],xlabel='Charged REs/frame')
    bd=pareto()['bd'][TA+'/all'][F+'_vs_'+C]['bd_cbr_pct']
    label(261,175,num(f'{bd:.1f}% BD-CBR vs B3'),7.4,N,True)
    label(261,188,rf"$\lambda_{{\rm RE}}$  {pr[0][0]:g} → {pr[-1][0]:.2f}    ·    {z[0]['mean_re']:,.0f} → {z[-1]['mean_re']:.0f} REs",6.75,V)
    label(261,200,f"Hold rate  {z[0]['hold_pct']:.2f}% → {z[-1]['hold_pct']:.2f}%",6.9)
    title(430,'(c)  Theorem 1 price margin')
    a=ax(374,57,131,89,'Δ hold rate (pp)')
    a.axvline(0,color=MUT,lw=.85);a.axhline(0,color=MUT,lw=.85)
    items=[]
    for k,b in pairs:
        z=contrast('theorem1_frozen_vs_prog',k,b);rows=[v['all'] for v in z['cells'].values()]
        x=col(rows,'delta_thm');y=col(rows,'delta_hold_pp');rho=spearmanr(x,y).statistic
        assert abs(rho-z['checks']['all']['hold']['spearman'])<1e-10
        items.append((k,('S²-PLH' if k==F else 'S²-PLH-Prog')+num(f'   ρ = {rho:.3f}')))
        plot(a,k,x*100,y,ls='',ms=4.3,mew=.5,mec='white')
    a.set(xlabel=r'Empirical margin  $100\,\widehat{\Delta}_{\rm thm}$  (pp)',xticks=[-2,0,2],ylim=(-4.05,.55))
    label(430,23,f'{len(rows)} regimes vs matched A3  ·  Spearman ρ',6.7)
    legend(430,40,items,1,6.8)
    label(430,179,r'$\widehat{\Delta}_{\rm thm}=\hat h_{\rm IR}-(\hat h+\hat b\,\widehat{L/A})$',8.4,N)
    label(430,196,'Positive margins predict fewer holds.\nNegative Δ hold means fewer observed.',6.6,MUT)
def fig3():
    ns=data('corpus_manifest')['test_sequences']
    title(153,f'(a)  Matched A3 comparisons across {ns} sequences')
    legend(154,24,[(F,'S²-PLH vs A3 (frozen match)'),(P,'S²-PLH-Prog vs A3 (Prog match)')],size=6.9)
    label(154,38,'PLH minus matched A3  ·  95% paired hierarchical bootstrap intervals',6.8,MUT)
    stats=[contrast('stats_pareto',*p) for p in pairs]
    cells=[(s,r) for s in suites for r in stats[0][s+'/all']['endpoints']['hold_pct']]
    names=[r.replace('TDL','').replace('StochBlockage','Block').replace('kmh','').replace('dB','').replace('_',' · ') for _,r in cells]
    assert [r for s,r in cells]==['TDLA_30kmh_6dB',TA,'TDLA_30kmh_10dB',TC,'TDLC_120kmh_8dB','StochBlockage_8dB',SB,TA,SB,TA,SB]
    for i,(s,r) in enumerate(cells):
        y=63+(i+.5)*17
        if i%2==0:box(4,y-8.5,301,17,'#F2F6F8')
        label(73,y,names[i],6.85,ha='right')
        if i in (0,7,9):label(6,y,['Xiph','DAVIS','HD720'][suites.index(s)],6.7,MUT,True,'left')
    label(40,54,'Channel',7.2,INK,True)
    for j,(ep,hdr) in enumerate([('hold_pct','Δ hold rate (pp)'),('psnr','Δ mean RGB PSNR (dB)')]):
        x=80+117*j
        label(x+53,54,hdr,7.3,INK,True)
        a=ax(x,63,106,187,grid='x');a.patch.set_alpha(0);a.set(yticks=[],ylim=(10.5,-.5))
        a.spines['left'].set_visible(False);a.axvline(0,color=MUT,lw=.8)
        for l,(k,b) in enumerate(pairs):
            for i,(s,r) in enumerate(cells):
                v=stats[l][s+'/all']['endpoints'][ep][r];lo,hi=v['bootstrap95'];m=v['delta']
                a.errorbar(m,i+(l-.5)*.38,xerr=[[m-lo],[hi-m]],capsize=1.55,capthick=.8,**pen(k,ls='',ms=3.5))
        if j:a.set(xticks=[-.6,-.3,0,.3],xlim=(-.81,.34))
        else:a.set(xticks=[-5,-4,-3,-2,-1,0,1],xlim=(-5.3,1.2))
    label(154,269,'A / C denote TDL profile  ·  speed (km/h)  ·  SNR (dB). Block shows SNR only.',6.6,MUT)
    for j,st in enumerate(stats):
        rows=[st[s+'/all']['endpoints']['hold_pct'][r] for s,r in cells]
        wins=sum(v['delta']<0 for v in rows);sig=sum(v['holm_p']<.01 for v in rows)
        pos=sum(st[s+'/all']['endpoints']['psnr'][r]['delta']>0 for s,r in cells)
        test=f'{sig} Xiph' if j==0 else str(sig)
        label(7,282+j*12,('Frozen' if j==0 else 'Prog')+f"   {wins}/{len(rows)} lower holds, {test} with Holm p < 0.01   ·   {pos}/{len(rows)} higher PSNR",6.65,[N,O][j],True,'left')
    box(312,4,.6,294,'#CDDAE2')
    title(414,'(b)  Codec adaptation')
    d=data('prog_codec_audit');z=d['stratified_bd_vs_frozen']
    label(414,24,f"DAVIS calibration  ·  {d['metrics']['all']['means']['frozen']['n']:,} wire rows",7)
    label(414,37,'Stratified BD-rate vs frozen BaseMAP (%)',7,MUT)
    for x,s in zip([344,399,451,492],['Codec','New params','Base','Full']):label(x,53,s,7,INK,True)
    par=sum(data('timing')['parameters'].values())
    for i,(k,s,params,c) in enumerate([('frozen','BaseMAP','0',N),('lca','LCA',f'+{par/1e6:.2f}M',V),('prog','Prog',str(d['weights']['added_parameters']),O)]):
        y=71+i*20
        if i%2==0:box(319,y-9,192,18,'#F2F6F8')
        label(344,y,s,7.05,c,True);label(399,y,params)
        for x,m in zip([451,492],['base','full']):
            q=z[k][m]['bd_rate_pct'] if k!='frozen' else 0
            if q:box(x+(16 if m=='base' else -16)+min(q,0)*1.52,y+5,abs(q)*1.52,2.2,c)
            label(x,y-1,num(f'{q:+.3f}' if 0<abs(q)<1 else f'{q:+.1f}' if q else '0'),7.4,c,True)
    label(414,131,'LCA tunes the decoder alone. Prog jointly tunes\nthe codec for erasures with no added parameters.',6.95)
    title(414,'(c)  Held-out and cold-start checks',155)
    label(414,170,'Mean paired Δ hold across regimes (pp)',7)
    a=ax(397,184,109,82,grid='x');a.axvline(0,color=MUT,lw=.7)
    for j,(k,b) in enumerate(pairs):
        st=stats[j];rows=[groups()[s+'/'+r] for s,r in cells if s==suites[0]]
        v=[np.mean([r[k][key]['hold_pct']-r[b][key]['hold_pct'] for r in rows]) for key in ['all','heldout_20']]
        v.extend(np.mean([r['delta'] for r in st['davis30/'+key]['endpoints']['hold_pct'].values()]) for key in ('all','p_only'))
        for i in (0,2):plot(a,k,v[i:i+2],[i,i+1],ms=4.3)
    a.set(yticks=range(4),yticklabels=[f"Xiph · all {count('xiph30')}",f"Xiph · held-out {len(pareto()['heldout_20'])}",'DAVIS · all','DAVIS · t ≥ 1'],ylim=(3.5,-.5),xlim=(-3.2,.1),xticks=[-3,-2,-1,0])
    a.axhline(1.5,lw=.65,color=GRID)
    label(414,290,'Equal weight per regime  ·  same matches as (a)',6.6,MUT)
@lru_cache(None)
def trajectories():
    # Join the two exported job-level summaries to their R2 frame logs.
    d=pareto();label='xiph30/'+SB;g=d['groups'][label]
    def pick(arm):
        return next(k for k in g[arm]['runs'] if d['runs'][k]['job']['name']=='highway' and d['runs'][k]['job']['seed']==0)
    ids={arm:pick(arm) for arm in [F,M,U]}
    rows={}
    for line in src(ROOT.parent/'eval_neural_r2/trajectories_r2.json').open('rb'):
        if b'xiph30__highway__' in line[:55]:
            key,blob=line.rstrip(b',\n}').split(b'":',1)
            key=key.split(b'"')[-1].decode()
            if key in ids.values():rows[d['runs'][key]['job']['arm']]=json.loads(blob)
    if M not in rows:rows[M]=read(src(ROOT.parent/'eval_neural_r2/runtime/jobs'/(ids[M]+'.json')))['rows']
    x=rows[F];ps={}
    for arm,r in rows.items():
        assert np.array_equal(col(x,'key'),col(r,'key'))
        ps[arm]=col(r,'psnr')
        assert abs(ps[arm].mean()-d['runs'][ids[arm]]['metrics']['all']['psnr'])<1e-6
    b=next(r for r in data('results_conv')['runs'] if r['name']=='highway' and r['seed_idx']==0 and r['regime']==SB and r['arm']==C)
    raw=read(src(ROOT.parent/'eval_r2/runtime/jobs'/(b['job_id']+'.json')))
    assert all(b[k]==v for k,v in raw['job'].items())
    ps[C]=np.array(raw['quality']['rgb_psnr_db'])
    assert abs(ps[C].mean()-b['metrics']['rgb_psnr_db'])<1e-5
    assert np.allclose(col(x,'shadow'),col(raw['log'],'shadow_db'))
    return x,ps,b
def fig4():
    x,ps,b=trajectories();t=col(x,'t')
    title(108,'(a)  Unseen stochastic blockage')
    label(108,23,f"Highway  ·  {b['regime'].split('_')[-1][:-2]} dB  ·  seed {b['seed_idx']}  ·  {len(t)} frames",7)
    shade='#F9E6D6';blue='#C3DBEA'
    legend(108,37,[(Line2D([],[],lw=1,color=N),'MIESM'),(band(blue),r'$\mu_t^-\,±\,\sigma_t^-$'),(band(shade),'Blockage')])
    top=ax(32,50,177,57,'SINR (dB)');bot=ax(32,149,177,62,'RGB PSNR (dB)')
    for a in [top,bot]:
        for i in t[col(x,'shadow')>0]:a.axvspan(i-.5,i+.5,fc=shade,lw=0,zorder=-3)
        a.set(xlim=(-.5,t[-1]+.5),xticks=[0,20,40,60,80,100,t[-1]])
    mu=col(x,'mu');sig=col(x,'sigma')
    top.fill_between(t,mu-sig,mu+sig,color=blue);top.plot(t,mu,color=V,lw=.65)
    top.plot(t,col(x,'actual'),color=N,lw=.9);top.tick_params(labelbottom=False)
    legend(108,123,[(F,'S²-PLH'),(M,'A3-Matched'),(C,'B3 H.265 + RPS'),(U,'A1 unguarded')],2,6.65)
    for k in (U,C,M,F):plot(bot,k,t,ps[k],marker='',lw=.92 if k==F else .82)
    q=(col(x,'outcome')=='B')&col(x,'rescue')&(col(x,'mode')=='PLH')
    bot.scatter(t[q],ps[F][q],marker='*',s=24,facecolor='#F2B642',edgecolor=INK,lw=.4,zorder=6)
    legend(108,140,[(Line2D([],[],ls='',marker='*',mfc='#F2B642',mec=INK,mew=.5),f'{q.sum()} RV2 base rescues')])
    bot.set_xlabel('Frame index')
    title(276,'(b)  Static AWGN')
    title(426,'(c)  Mobility and CSI delay')
    label(364,23,f"Leaky Kalman filter  ·  {count('xiph30')} Xiph clips",7)
    legend(365,36,[(F,'S²-PLH'),(M,'A3-Matched'),(P,'S²-PLH-Prog')])
    aw=sorted((int(k.split('_')[-1][:-2]),v) for k,v in groups().items() if k.startswith('xiph30/AWGN_'))
    ctl=next(v for v in data('controller_audit')['xiph_v1'] if v['regime']=='AWGN_9dB' and v['arm']=='PLH')
    delay=[series('K1/'+reg+'/') for reg in (TA,TC)]
    label(279,50,'ACK bias control',6.95,MUT,True)
    label(385,50,'TDL-C',6.95,MUT,True)
    label(470,50,'TDL-A / C',6.95,MUT,True)
    for j,ep in enumerate(['psnr','hold_pct']):
        y=60+j*70;yl=['RGB (dB)','Hold (%)'][j]
        for i,(l,w,series1,arms) in enumerate([(241,76,aw,[F,M,P]),(355,64,series('speed/'),[F,M]),(442,60,delay[0],[F,M])]):
            a=ax(l,y,w,49,yl if i!=2 else '')
            for arm in arms:
                plot(a,arm,[p for p,v in series1],[v[arm]['all'][ep] for p,v in series1],ms=3.15)
                if i==2:
                    plot(a,arm,[p for p,v in delay[1]],[v[arm]['all'][ep] for p,v in delay[1]],ls=':',marker='^',ms=3.3)
            a.yaxis.set_major_locator(MaxNLocator(3))
            a.set_xticks([[p for p,_ in aw],[10,60,120],[1,2,3]][i])
            if j:a.set_xlabel(['SNR (dB)','Speed (km/h)','CSI delay K₁'][i])
            else:a.tick_params(labelbottom=False)
    n=ctl['r1']['frames']//ctl['r1']['clips_x_seeds']
    clips=len(set(v['name'] for v in ctl['clips']))
    label(274,210,f"{snr(ctl['regime'])} dB  ·  {clips} clips  ·  R1 → R2",6.85,N,True)
    label(274,221,f"{ctl['r1']['holds_per_clip']:.1f} → {ctl['r2']['holds_per_clip']:.1f} holds / {n} frames",6.65)
    label(274,231,f"{ctl['r1']['psnr']:.2f} → {ctl['r2']['psnr']:.2f} dB (paired)",6.7)
    label(427,210,f'Both sweeps at {snr(TC)} dB',7,MUT,True)
    label(427,222,'Delay uses triangles for TDL-C',6.85)
    label(427,232,'and circles / squares for TDL-A.',6.85)
def mimo():
    # Restrict both antenna configurations to the same Xiph seed as the stress run.
    d=pareto();out={}
    for reg in [TA,SB]:
        for rx in [4,2]:
            g=d['groups'][('MIMO/' if rx==2 else 'xiph30/')+reg]
            for k in (F,M):
                runs=[d['runs'][i] for i in g[k]['runs'] if d['runs'][i]['job']['seed']==0]
                assert len(runs)==count('xiph30') and all(r['job']['rx']==rx for r in runs)
                out[reg,rx,k]=[np.mean([r['metrics']['all'][m] for r in runs]) for m in ['psnr','hold_pct']]
            z=[r['metrics'] for r in data('results_conv')['runs'] if r['split']=='xiph30' and r['regime']==reg and r['arm']==C and r['seed_idx']==0 and r['nr_rx']==rx]
            if z:
                assert len(z)==count('xiph30')
                out[reg,rx,C]=[np.mean(col(z,'rgb_psnr_db')),100*np.mean(col(z,'hold_rate'))]
    return out
def feedback():
    out={}
    for key,v in groups().items():
        if key.startswith('feedback/'):
            r=v[F];job=pareto()['runs'][r['runs'][0]]['job']
            out.setdefault(job['bits'],{}).setdefault((job['n2a'],job['a2n']),[]).append(r)
    return out
def fig5():
    title(85,'(a)  MIMO diversity loss')
    label(85,22,f"{count('xiph30')} Xiph clips  ·  seed 0",6.8)
    legend(85,35,[(F,'S²-PLH'),(M,'A3'),(C,'B3')])
    z=mimo();xx=np.array([0,1,2.5,3.5])
    for j,yl in enumerate(['RGB (dB)','Hold (%)']):
        a=ax(31,48+j*61,126,43,yl)
        for i,r in enumerate([TA,SB]):
            for k in [C,M,F]:
                u=[(xx[i*2+l],z[r,rx,k][j]) for l,rx in enumerate([4,2]) if (r,rx,k) in z]
                offset={M:-.085,F:.085,C:-.255}[k]
                xx1,yy1=zip(*u)
                plot(a,k,np.array(xx1)+offset,yy1,ms=3.85)
        a.axvline(xx.mean(),color=GRID,lw=.55)
        a.set(xticks=xx,xticklabels=['8×4','8×2']*2,xlim=(-.52,3.9))
        a.yaxis.set_major_locator(MaxNLocator(3))
        if not j:a.tick_params(labelbottom=False)
    label(57,104,f'TDL-A  {snr(TA)} dB',6.65,MUT,True);label(131,104,f'Block  {snr(SB)} dB',6.65,MUT,True)
    gain=[z[r,2,F][0]-z[r,2,M][0] for r in [TA,SB]]
    label(85,173,f"8×2 TDL-A holds   {z[TA,2,M][1]:.1f}% → {z[TA,2,F][1]:.1f}%",7,N,True)
    label(85,185,f'8×2 gain vs matched A3   +{min(gain):.2f} to +{max(gain):.2f} dB',6.65)
    label(85,199,'B3 H.265 + RPS measured at 8×4 only',6.55,MUT)
    title(260,'(b)  PUCCH flips and CRC width')
    label(260,22,'S²-PLH  ·  mean over both channels in (a)',6.8)
    fb=feedback();bits=sorted(fb);eps=sorted(fb[bits[0]])
    colors=[R,V,T,N];marks=['x','D','s','o'];lines=['--',':','-.','-']
    handles=[(Line2D([],[],color=c,marker=m,mfc='white',ls=l,lw=1,ms=3.6),f'{w} bit') for w,c,m,l in zip(bits,colors,marks,lines)]
    legend(260,35,handles,size=6.5,spacing=.8)
    for j,ep in enumerate(['psnr','hold_pct']):
        a=ax(202,48+j*56,137,40,['RGB (dB)','Hold (%)'][j])
        for i,w in enumerate(bits):
            y=[np.mean([r['all'][ep] for r in fb[w][e]]) for e in eps]
            a.plot(np.arange(len(y))+(i-1.5)*.072,y,marker=marks[i],color=colors[i],ls=lines[i],lw=1,ms=3.4,mfc='white')
        a.margins(y=.155)
        a.set_xticks(range(len(eps)),['Clean' if not u and not v else f'{100*u:g}/{100*v:g}' for u,v in eps])
        a.yaxis.set_major_locator(MaxNLocator(3))
        if not j:a.tick_params(labelbottom=False)
        else:a.set_xlabel('NACK→ACK / ACK→NACK (%)')
    def total(bit,k):return sum(r['counts'][k] for z in fb[bit].values() for r in z)
    errs=[total(w,'invalid_rans_terminations') for w in bits]
    drift=sum(total(w,'silent_drift_frames') for w in bits)
    frames=sum(r['frames'] for v in fb.values() for z in v.values() for r in z)
    extra=total(bits[0],'holds')/total(bits[-1],'holds')-1
    label(260,173,'rANS errors by width   '+' / '.join(f'{e:,}' for e in errs),6.8,INK,True)
    label(260,185,f'Without a tag, {extra:.0%} more holds than CRC-{bits[-1]}',6.65)
    label(260,199,f'Silent drift   {drift} / {frames:,} frames',7,N,True)
    title(433,'(c)  Two-slot guard')
    p=data('protocol_proof');e=p['exhaustive'];sim=p['simulation'];rc=e['recovery_counts']
    label(433,23,'Exhaustive state enumeration',6.85)
    box(361,33,146,29,PALE)
    for x,k in [(396,'states'),(470,'transitions')]:
        label(x,43,f'{e[k]:,}',10,N,True);label(x,55,k,6.7)
    label(433,75,'Failed probes before forced IDR',7.05,INK,True)
    a=ax(386,86,116,56,'States')
    keys=sorted(rc,key=int);values=[rc[k] for k in keys]
    bars=a.bar(range(len(rc)),values,color=[T]+[N]*(len(rc)-1),width=.63,ec=INK,lw=.4)
    a.set(xticks=range(len(rc)),xticklabels=['Inter']+keys[1:],ylim=(0,max(values)*1.25))
    a.bar_label(bars,padding=1,fontsize=6.7)
    label(433,160,'Inter succeeds without an IDR.',6.75,MUT)
    label(433,174,'Simulation with collision-free tags',6.65)
    label(433,187,f"{sim['counts']['unsafe_accepts']} / {sim['transitions']:,}",9.4,N,True)
    label(433,199,'unsafe accepts / transitions',6.9)
FILM=ROOT.parent/'eval_neural_r2/filmstrip_hd720/rv2'
def fig6():
    d=read(src(FILM/'manifest.json'));frames=d['frames']
    assert d['clip'].startswith('park_joy')
    W0,H0=Image.open(FILM/f'Ground_Truth_t{frames[0]:02}.png').size
    label(6,10,f'ParkJoy   /   {W0} × {H0}',9,INK,True,'left')
    label(510,10,f"Stochastic blockage  ·  {d['regime'].split('_')[-1][:-2]} dB  ·  seed {d['seed']}  ·  same crop in every frame",7.4,MUT,False,'right')
    x0,y0,x1,y1=d['crop_xyxy']
    w=83.2;h=w*H0/W0
    for i,(k,name,sub,c) in enumerate([('Ground_Truth','Ground truth','Source',INK),(C,'B3','H.265 + RPS\n+ RPR',B),
                    (A,'A3-Matched','Equal-RE\nneural IR',T),(P,'S²-PLH-Prog','Ours',O)]):
        y=36+i*71.8
        label(41,y+20,name,8.25,c,True);label(41,y+36,sub,7.15)
        previous=None
        for j,t in enumerate(frames):
            x=82+j*86.1
            if i==0:label(x+w/2,26,f't = {t}',8,N,True)
            def add_image(suffix,x,y,w,h):
                im=Image.open(src(FILM/f'{k}_t{t:02}{suffix}.png'))
                a=ax(x,y,w,h,grid=None);a.set_axis_off()
                a.imshow(im,interpolation='none',aspect='auto')
                return np.asarray(im)
            im=add_image('',x,y,w,h)
            assert im.shape[:2]==(H0,W0)
            edge='#FFDA65'
            box(x+x0/W0*w,y+y0/H0*h,(x1-x0)/W0*w,(y1-y0)/H0*h,'none',edge,.8,4)
            iw=37;ih=iw*(y1-y0)/(x1-x0)
            crop=add_image('_crop',x+.7,y+h-ih-.7,iw,ih)
            assert np.array_equal(im[y0:y1,x0:x1],crop)
            box(x+.7,y+h-ih-.7,iw,ih,'none',edge,.8,4)
            if i:
                r=d['rows'][k][j];assert r['t']==t
                status=r['outcome']
                if status in ('F','ok_full'):badge,bg,fg='Full','#E8F2F0','#165F56'
                elif status in ('H','hold_phy_crc'):
                    badge,bg,fg='Hold',R,'white'
                    assert np.array_equal(im,previous)
                else:
                    assert status=='B' and r['rescue']
                    badge,bg,fg='RV2 base rescue','#98430A','white'
                box(x,y+h+1,w,12.5,bg)
                label(x+w/2,y+h+7.3,badge,7.2,fg,True)
            else:
                label(x+w/2,y+h+7.3,('Unblocked' if not d['rows'][P][j]['shadow'] else 'Blocked'),6.8,MUT)
            previous=im

def build(index):
    global fig,width,height
    name,H=specs[index-1];fig=plt.figure(figsize=(7.16,H),dpi=300)
    width,height=fig.get_size_inches()*72
    globals()[f'fig{index}']()
    fig.canvas.draw()
    return fig
def text_audit(f):
    renderer=f.canvas.get_renderer();found=[];problems=[]
    # Matplotlib retains spare tick objects just outside the view limits.
    ticks=set();drawn=set()
    for a in f.axes:
        for axis in (a.xaxis,a.yaxis):
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():ticks.update([tick.label1,tick.label2])
            if a.axison:
                for tick in axis._update_ticks():drawn.update([tick.label1,tick.label2])
    for t in f.findobj(mpl.text.Text):
        if t in ticks-drawn:continue
        if not t.get_visible() or not t.get_text():continue
        q=t.get_window_extent(renderer);s=t.get_text()
        if not q.width or not q.height:continue
        if q.x0<0 or q.y0<0 or q.x1>f.bbox.width or q.y1>f.bbox.height:problems.append(('clipped',s))
        for v,p in found:
            if q.overlaps(p) and min(q.x1,p.x1)-max(q.x0,p.x0)>.1 and min(q.y1,p.y1)-max(q.y0,p.y0)>.1:
                problems.append(('overlap',s,v))
        found.append((s,q))
    return problems
def encode(f,ext):
    buf=io.BytesIO()
    meta={'pdf':{'CreationDate':None},'svg':{'Date':None},'png':{}}[ext]
    f.savefig(buf,format=ext,dpi=300,metadata=meta)
    return buf.getvalue()
def audit_sources():
    # Include independent cross-check files even where the plot uses a summary.
    for name in ['quality','validation','results_neural','ppv_audit']:
        data(name)
def generate():
    OUT.mkdir(exist_ok=True);info={}
    for i in (list(map(int,sys.argv[1:])) or range(1,7)):
        name,H=specs[i-1];print(name,flush=True)
        f=build(i);problems=text_audit(f)
        if problems:raise ValueError(problems)
        formats={}
        for ext in ('png','pdf','svg'):
            path=OUT/(name+'.'+ext);path.write_bytes(encode(f,ext));formats[ext]=sha(path)
        info[name]=dict(inches=[7.16,H],dpi=300,sha256=formats)
        plt.close(f)
    if len(info)!=6:return
    audit_sources()
    obj=dict(figures=info,sources={os.path.relpath(p,ROOT):sha(p) for p in sorted(sources)},
        arms={'S²-PLH':F,'S²-PLH-Prog':P,'A3 matched to frozen':M,'A3 matched to Prog':A,'B3':C},
        verification_inputs=['quality_r2.json','validation_r2.json','results_neural_r2.json','ppv_audit_r2.json'],
        notes=[
        'Figure 1 pools canonical full frames, alternating partial frames and both progressive wire directions. Continuous payload, robust dominates flag. PPV metrics are in-sample.',
        'Figure 2 uses per-suite luma curves and grant and price sweeps at seed 0. Spearman uses signed PLH minus A3 changes across all regimes.',
        'Figure 3 uses all-frame primary contrasts and stratified BD rates. Robustness means weight regimes equally. DAVIS t >= 1 excludes the starting frame only.',
        'Figure 4 uses Highway seed 0. B3 and frozen-matched A3 frame logs are joined via verified job identifiers. The paired 9 dB controller audit uses the original ten clips. Curves show all thirty clips. RV2 stars require PLH mode, a successful rescue and a base outcome.',
        'Figure 5 uses seed 0 in both MIMO configurations. B3 is available at 8x4 only. Feedback means pool TDL-A and blockage equally. Inter is the separate no-IDR case. Horizontal offsets distinguish methods at identical categorical settings.',
        'Figure 6 uses the supplied Prog frames, badges and exact native crops. Full-resolution pixels embedded in PDF/SVG with editable annotations.'])
    (OUT/'figure_manifest_r2.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    paths=[ROOT/'scripts'/s for s in ('make_figures_r2.py','verify_figures_r2.py')]+[OUT/'figure_manifest_r2.json']+[OUT/(n+'.'+ext) for n in info for ext in ('pdf','svg','png')]
    (ROOT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in paths))
if __name__=='__main__':generate()
