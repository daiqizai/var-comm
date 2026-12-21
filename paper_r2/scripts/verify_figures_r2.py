"""Independently audit R2 data reductions, then replay the figure exports in memory."""
import sys
sys.dont_write_bytecode=True
import make_figures_r2 as m
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,re,xml.etree.ElementTree as ET
import fitz
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.stats import spearmanr
from make_figures_r2 import ROOT,OUT,F,M,C,P,TA,SB,data,pareto,groups,col,sha
if not __debug__:raise RuntimeError('Run without -O')
def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-9)
def hardware_phase():
    for row in data('cross_hardware')['results']:
        s=row['summary'];frames=row['frames']
        assert Counter(col(frames,'status'))==s['counts'] and len(frames)==s['frames']
        close(np.mean(col(frames,'loss_db')),s['loss_db'])
        if row['mode']=='canonical':
            assert all(r['status']=='exact' and r['state_loss_db']==0 for r in frames)
        else:assert all(r['status']!='exact' for r in frames if r['t']==0)
    part=data('partial')
    assert len(part['rows'])==sum(col(part['rows'],'exact'))==part['frames']
    w=data('prog_codec_audit')['wire']
    for k,s in w['summary'].items():
        assert sum(sum(r[k]['checked'].values()) for r in w['runs'])==s['exact']
        for ep in ['invalid_terminations','silent_drift']:assert sum(r[k][ep] for r in w['runs'])==s[ep]==0
    phase=data('theorem1_phase');g=phase['grid'];z=g['points']
    assert len({(r['mu'],r['sigma']) for r in z})==len(z)==494
    for r in z:
        for k in ('plh','ir','single'):close(r[k]['charge'],g['N'])
        assert r['dominates']==all(r[k][q]-r['plh'][q]>1e-10 for q in ('hold','excess') for k in ('ir','single'))
    for r in g['summary']:
        assert r['dominates']==[v['sigma'] for v in z if v['mu']==r['mu'] and v['dominates']]
    pp=data('ppv_len_cal');orig=data('ppv_audit')
    assert sum(col(pp['rows'],'trials'))==pp['trials']
    close(orig['overall']['all']['log10_rmse'],pp['original']['all']['fixed']['log10_rmse'])
    for group,rows in [('pooled',pp['rows']),('original',pp['rows'][:len(orig['rows'])])]:
        y=col(rows,'bler');use=(y>=.01)&(y<=.10)
        for method in ('fixed','width_fit'):
            p=col(rows,method);stats=pp[group]['all'][method]
            close(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2),stats['r2'])
            close(np.sqrt(np.mean(np.log10(np.maximum(p[use],1e-300)/y[use])**2)),stats['log10_rmse'])
def rd_and_wireless():
    d=pareto()
    assert d['charge_violations']==d['capacity_violations']==0
    for name in ['source_rd_neural','source_rd_conv']:
        source=data(name);bins=defaultdict(list)
        for r in source['clips']:bins[r['suite'],r['method'],r['qp']].append(r)
        for key,curves in source['curves'].items():
            if 'heldout' in key:continue
            s=key.split('/')[0]
            for method,points in curves.items():
                for point in points:
                    runs=bins[s,method,point['qp']]
                    assert len(runs)==m.count(s)
                    for ep in ('psnr_y','bpp'):close(np.mean(col(runs,ep)),point[ep])
    for key,g in groups().items():
        for arm,v in g.items():
            if arm not in (F,M,P,'A3',C,m.A):continue
            records=d['conventional'] if arm==C else d['runs']
            for scope in ('all','heldout_20'):
                if scope not in v:continue
                z=[records[k] for k in v['runs'] if scope=='all' or records[k]['job']['name'] in d['heldout_20']]
                for ep in ('psnr','hold_pct','mean_re'):
                    close(np.mean([r['metrics']['all'][ep] for r in z]),v[scope][ep])
            if key.startswith('feedback/'):
                for ep in ['holds','invalid_rans_terminations','silent_drift_frames']:
                    assert sum(records[k]['counts'][ep] for k in v['runs'])==v['counts'][ep]
    curves=[[r[k]['all'] for _,r in m.series('grant/'+TA+'/')] for k in (F,C)]
    lo=max(min(col(z,'psnr')) for z in curves);hi=min(max(col(z,'psnr')) for z in curves)
    areas=[PchipInterpolator(col(z,'psnr'),np.log(col(z,'mean_re'))).integrate(lo,hi) for z in curves]
    close(np.expm1((areas[0]-areas[1])/(hi-lo))*100,d['bd'][TA+'/all'][F+'_vs_'+C]['bd_cbr_pct'])
    for arm,b in m.pairs:
        z=m.contrast('theorem1_frozen_vs_prog',arm,b)
        assert len(z['cells'])==18
        xs=[];ys=[]
        for key,row in z['cells'].items():
            g=groups()[key];v=row['all'];h=g[arm]['all']['hold_pct'];comp=g[b]['all']['hold_pct']
            close(h-comp,v['delta_hold_pp'])
            close((comp-h)/100-v['b']*row['mean_L']/row['mean_A'],v['delta_thm'])
            xs.append(v['delta_thm']);ys.append(v['delta_hold_pp'])
        close(spearmanr(xs,ys).statistic,z['checks']['all']['hold']['spearman'])
def forest():
    runs=pareto()['runs'];meta=data('stats_pareto')
    draws,seed=map(int,re.findall(r'\b\d+\b',meta['bootstrap']))
    for arm,b in m.pairs:
        rng=np.random.default_rng(seed)
        for scope,tab in m.contrast('stats_pareto',arm,b).items():
            suite,metric_scope=scope.split('/')
            for ep,rows in tab['endpoints'].items():
                adjusted=0
                for i,r in enumerate(sorted(rows.values(),key=lambda r:r['p'])):
                    adjusted=min(1,max(adjusted,(len(rows)-i)*r['exact_count']/r['assignments']))
                    close(adjusted,r['holm_p'])
                for reg,r in rows.items():
                    g=groups()[suite+'/'+reg]
                    def values(k):
                        z={(runs[q]['job']['name'],runs[q]['job']['seed']):runs[q]['metrics'][metric_scope][ep] for q in g[k]['runs']}
                        return np.array([[z[n,i] for i in tab['seeds']] for n in tab['names']])
                    diff=values(arm)-values(b)
                    close(diff.mean(axis=1),r['clip_means']);close(diff.mean(),r['delta'])
                    # Preserve original random stream, including the unplotted P10 endpoint.
                    n,k=diff.shape;means=[]
                    for _ in range(draws//500):
                        ci=rng.integers(n,size=(500,n,1));si=rng.integers(k,size=(500,n,k))
                        means.append(diff[ci,si].mean(axis=(1,2)))
                    close(np.percentile(np.concatenate(means),[2.5,97.5]),r['bootstrap95'])
    val=data('validation')
    for k,v in val['summary'].items():
        rows=[r for r in val['rows'] if r['type']==k]
        close(np.mean(col(rows,'gain_db')),v['mean']['gain_db'])
    a=data('prog_codec_audit')
    assert a['metrics']['all']['means']['frozen']['n']==data('quality')['matching_rate_and_full_rows']
    for arm,vals in a['stratified_bd_vs_frozen'].items():
        for side,v in vals.items():
            rates=[a['metrics'][f'{kind}_{i}']['bd_vs_frozen'][arm][side]['bd_rate_pct'] for i in range(4) for kind in ['I1','I2','I3','P','P']]
            close(np.mean(rates),v['bd_rate_pct'])
def traces():
    proof=data('protocol_proof')['exhaustive']
    assert sum(proof['recovery_counts'].values())==proof['states']
    s=data('controller_audit')
    for row in s['xiph_v1']:
        for k in ('r1','r2'):
            v=row[k];close(v['holds']/v['clips_x_seeds'],v['holds_per_clip'])
    d=pareto();original=data('results_neural')
    for arm in (F,m.U):
        for key in d['groups']['xiph30/'+SB][arm]['runs']:
            assert original['runs'][key]['metrics']==d['runs'][key]['metrics']
    film=m.read(m.FILM/'manifest.json')
    for k,rows in film['rows'].items():
        assert list(col(rows,'t'))==film['frames']
        if k!=C:
            key=next(q for q in groups()[film['suite']+'/'+film['regime']][k]['runs'] if d['runs'][q]['job']['name']==film['clip'] and d['runs'][q]['job']['seed']==film['seed'])
            assert d['runs'][key]['job']['peak']==film['peak'][k]
def audit_file(path,index,H):
    if path.suffix=='.png':
        with Image.open(path) as im:
            assert im.size==(2148,round(H*300)) and abs(im.info['dpi'][0]-300)<.01
            im.verify()
    if path.suffix=='.pdf':
        with fitz.open(path) as doc:
            p=doc[0]
            assert len(doc)==1 and abs(p.rect.width-7.16*72)<.001 and abs(p.rect.height-H*72)<.001
            assert len(p.get_text())>90 and all(f[1]=='ttf' and f[2]=='Type0' for f in p.get_fonts())
            assert len(p.get_images())==(40 if index==6 else 0)
            if index==6:assert Counter(q[2:4] for q in p.get_images())=={(1280,720):20,(320,240):20}
            for x,y,X,Y,*_ in p.get_text('words'):
                assert min(x,y)>=0 and X<=p.rect.width and Y<=p.rect.height,(path,x,y,X,Y)
    if path.suffix=='.svg':
        root=ET.parse(path).getroot()
        assert len(root.findall('.//{*}text'))>10 and len(root.findall('.//{*}image'))==(40 if index==6 else 0)
        close(list(map(float,root.get('viewBox').split()))[2:],[515.52,H*72])
def main():
    manifest=json.loads((OUT/'figure_manifest_r2.json').read_text())
    sums=(ROOT/'SHA256SUMS').read_text().splitlines()
    assert len(sums)==21
    for line in sums:
        digest,path=line.split(maxsplit=1);assert sha(ROOT/path)==digest,path
    upstream={}
    for folder in ROOT.parent.glob('*_r2'):
        if folder!=ROOT and (folder/'SHA256SUMS').exists():
            for line in (folder/'SHA256SUMS').read_text().splitlines():
                digest,path=line.split(maxsplit=1);upstream[folder/path]=digest
    for key,digest in manifest['sources'].items():
        p=(ROOT/key).resolve()
        assert sha(p)==digest and upstream.get(p,digest)==digest,key
    assert pareto()['original_sha256']==sha(ROOT.parent/'eval_neural_r2/results_neural_r2.json')
    assert pareto()['conventional_sha256']==sha(ROOT.parent/'eval_r2/results_conv_r2.json')
    print('Verified source and deliverable checksums',flush=True)
    for test in (hardware_phase,rd_and_wireless,forest,traces):
        test();print('Passed',test.__name__,flush=True)
    for i,(name,H) in enumerate(m.specs,1):
        f=m.build(i);issues=m.text_audit(f);assert not issues,(name,issues)
        for ext in ['png','svg','pdf']:
            p=OUT/(name+'.'+ext)
            audit_file(p,i,H)
            # Exact replay checks every data mark, annotation and image against the source files.
            assert hashlib.sha256(m.encode(f,ext)).hexdigest()==sha(p)==manifest['figures'][name]['sha256'][ext],p
        m.plt.close(f);print('Verified',name,flush=True)
    assert m.sources=={(ROOT/k).resolve() for k in manifest['sources']}
    print(f"PASS  {len(m.sources)} inputs, 6 figures, 18 reproducible exports")
if __name__=='__main__':main()
