"""Markdown tables from the audited JSON. Generate beside the figure files."""
from audit import OUTPUT,Path,json
data=json.loads(OUTPUT.read_text())
rows=data['results']
dev=data['predictions']['dev']
def table(cols,body):
    assert all(len(t)==len(cols) for t in body)
    return '\n'.join('| '+' | '.join(map(str,t))+' |' for t in [cols,['---']+['---:']*(len(cols)-1)]+body)+'\n'
def group(name): return [rows[k] for k in data['experiments'][name]]
def pct(v): return f'{100*v:.1f}'
def f(v): return f'{v:.2f}'
def interval(x,percent=True):
    h=pct if percent else f
    return h(x['mean'])+' ['+', '.join(map(h,x['ci95']))+']'
def m(row,method='blind'): return row['methods'][method]['metrics']
def score(row,method='blind'): return pct(m(row,method)['frame_all_lt45'])
def short(row): return {'standard':'Standard','odd':'Odd','swin':'Swin','vae':'VAE'}[row['cell'].split('_')[0]]
def probe(row): return dev[row['dev_id']]
def pair(row): return f(probe(row)['Pi_Flip_SNR'])+' / '+f(probe(row)['Local_Curvature_Kappa'])
def stats(row):
    a=m(row)
    return [pct(a['half_turn_binary_acc_lt90']),f(a['tv_lower_bound']),f(a['K_2_unit_pilots']),
            pct(a['block_mod_pi_lt10']),pct(a['block_ge135_halfturn']),score(row),pct(a['frame_all_lt10'])]
def emit(name,cols,body):
    Path('tables',name+'.md').write_text(table(cols,body))
Path('tables').mkdir(exist_ok=True)
all1=group('B1')
keys=['Binary %','TV','K₂','Mod10 %','≥135° %','F45 %','F10 %']
emit('b1',['Codec','dB','Π / κ','Δ>0 %','Policy']+keys,
    [[short(r),r['snr_db'],pair(r),pct(probe(r)['delta_J_pi']['positive']),r['prediction']['policy'],*stats(r)] for r in all1])
emit('quality',['Codec','dB','Clean','Known','Blind','Sign2','Pilot2','Pilot8','Chosen','Chosen F45 %'],
     [[short(r),r['snr_db'],f(r['clean']['mean']),f(r['known_phase']['mean']),
      *[f(m(r,key)['mean_psnr_db']) for key in ['blind','sign2','pilot2','pilot8',r['prediction']['policy']]],
      score(r,r['prediction']['policy'])] for r in all1])
emit('agg',['Codec','Blind F45 %','Chosen F45 %','Δ F45 pp','Extra symbols','Chosen PSNR','Known PSNR'],
     [[key,interval(a['blind']['frame_all_lt45']),interval(a['selected']['frame_all_lt45']),
       interval(a['selected']['delta_frame45_vs_blind']),a['selected_mean_extra_symbols'],
       interval(a['selected']['mean_psnr_db'],False),f(a['known_psnr_db']['mean'])] for key,a in data['B1_aggregate'].items()])
emit('pilot',['Codec','dB','Blind','Sign coverage','Sign2 expected','Sign2 observed','Pilot2','Pilot8','Rescued / harmed'],
     [[short(r),r['snr_db'],score(r),pct(m(r)['frame_mod_pi_lt45']),pct(r['sign2_conditional_frame45']['mean']),
      *[score(r,key) for key in ['sign2','pilot2','pilot8']],
      ' / '.join(str(r['methods']['sign2']['vs_blind'][x]) for x in ['rescued','harmed'])] for r in all1])
emit('b2',['k','dB','Lᵦ','Π / κ','L₂',*keys,'Known dB','Blind dB'],
      [[r['k_ch'],r['snr_db'],r['symbols_per_block'],pair(r),f(m(r)['L_2']),*stats(r),
        f(r['known_phase']['mean']),f(m(r)['mean_psnr_db'])] for r in sorted(group('B2'),key=lambda r:({32:0,16:1,64:2}[r['k_ch']],r['snr_db']))])
for name in ['B3_fixed_total','B3_fixed_block']:
    emit(name,['G','Layout','k','Lᵦ','Scores','Π / κ','Binary %','K₂','Mod10 %','Block45 %','F45 %','F10 %','Blind dB'],
        [[r['G'],r['packing'],r['k_ch'],r['symbols_per_block'],r['trace']['coarse_scores'],pair(r),
         pct(m(r)['half_turn_binary_acc_lt90']),f(m(r)['K_2_unit_pilots']),pct(m(r)['block_mod_pi_lt10']),
         pct(m(r)['block_lt45']),score(r),pct(m(r)['frame_all_lt10']),f(m(r)['mean_psnr_db'])]
         for r in sorted(group(name),key=lambda r:r['G'])])
emit('paired',['G','k','Lᵦ','Δ F45 pp','Δ Mod10 pp','Δ PSNR dB'],
       [[rows[key]['G'],rows[key]['k_ch'],rows[key]['symbols_per_block'],interval(d['frame_all_lt45']),
       interval(d['block_mod_pi_lt10']),interval(d['mean_psnr_db'],False)] for key,d in data['B3_stride_minus_tile'].items()])
emit('validation',['Group','Target','Correct','TP','TN','FP','FN'],
     [[k,lab,str(v[name]['correct'])+'/'+str(v[name]['total']),*[v[name][q] for q in ('TP','TN','FP','FN')]]
      for k,v in data['validation'].items() for name,lab in [('frame97','F45 ≥97%'),('mod90','Mod10 ≥90%')]])
emit('correlations',['Group','Π vs binary','κ vs Mod10','κ vs K₂'],
     [[k,*[f(s) for key,s in v.items() if key.endswith('spearman')]] for k,v in data['validation'].items()])
emit('split',['Codec','COCO blind %','Kodak blind %','COCO chosen %','Kodak chosen %'],
      [[short(all1[i]),*[pct(sum(r['methods'][r['prediction']['policy'] if chosen else 'blind']['by_source'][src]['frame_all_lt45']
        for r in all1[i:i+4])/4) for chosen in [False,True] for src in ['coco','kodak']]] for i in range(0,16,4)])
emit('pattern',['G','Layout','Coarse failures','Rescued','Harmed','Final failures','All ≥135°','Common offset'],
     [[r['G'],r['packing'],*[r['posthoc_failure_pattern'][k] for k in ['coarse_failed','coarse_rescued','coarse_harmed','failed','all_ge135','failed_but_within45_of_circular_mean']]] for r in group('B3_fixed_total')])
