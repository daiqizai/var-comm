from summarize import *

def table(h,rows):
    line=lambda r:'| '+' | '.join(map(str,r))+' |'
    return '\n'.join([line(h),line(['---']*len(h))]+[line(r) for r in rows])
def pct(x):return f'{x*100:.2f}%'
def num(x):return f'{x:.5f}'
def ci(d,digits=4):
    return f"{d['mean']:+.{digits}f} [{d['ci95'][0]:+.{digits}f}, {d['ci95'][1]:+.{digits}f}]"
def label(row):return f"B={row['B']} {row['channel'].upper() if row['channel']=='awgn' else 'Rayleigh'}"
def short(name):
    return (name.replace(PAM,'PAM').replace(CONT,'Continuous').replace(POST,'Posterior')
            .replace('AliasBit_','').replace('Hybrid_','').replace('Mismatch_','Alt / '))
def protocol(obj):
    g=obj['graphs']
    idtab=table(['Label','Formula','Enumerated','Monte Carlo','MC SE','Max absolute discrepancy'],
        ([k,*[f'{v[m]:.8f}' for m in ['theory','enumerated','mc','mc_se']],f"{v['max_abs_error']:.2e}"] for k,v in g['identity'].items()))
    names={'p3':'B=4, 3+1','p5':'B=6, 5+1','p4':'B=6, 4+2','r3':'Alternate 3+1','r5':'Alternate 5+1'}
    def value(c,k):
        return pct(c[k]['CutRatio_Top1pct']) if k in c else '—'
    rows=[]
    for key,desc in names.items():
        c=g[key]['cuts']
        rows.append([desc,*[value(c,x) for x in ['IndexMSB','SemanticKMeans','RandomHash','AliasBit_MaxCut','Mismatched']],
          pct(c['AliasBit_MaxCut']['weighted_cut'])])
    cuttab=table(['Graph','MSB','Semantic','Random','Own cut','Transferred cut','Own weighted cut'],rows)
    c=g['p4']['cuts']
    cuttab+=f"\n\nOn 4+2 the second bit alone separates {value(c,'Second')} of the top pairs. Either bit separates {value(c,'Either')}. The measured dot product is {c['Either']['dot']:.0f}."
    return Path('protocol.md').read_text().replace('@IDENTITY@',idtab).replace('@CUTS@',cuttab)

def results(obj):
    sections=[]
    for r in obj['sweeps']:
        if r['dataset']!='pooled':continue
        sections.append('### '+label(r))
        rows=[]
        for name,v in r['means'].items():
            rows.append([short(name),f"{v['psnr']:.3f}",*[f'{v[m]:.4f}' for m in MAIN[1:5]],f"{v['Embedding_MSE']:.6f}",pct(v['Token_Top1_Acc'])])
        sections.append(table(['Method','PSNR','SSIM','MS-SSIM','LPIPS ↓','DINO','MSE ↓','Top-1'],rows))
        comps=[(FROZEN,'Hybrid_RandomHash'),(FROZEN,'Hybrid_SemanticKMeans'),(JOINT,FROZEN),(JOINT,CONT),(JOINT,POST),
               (JOINT+'_T05',POST+'_T05'),(JOINT+'_MAP',POST+'_MAP'),(ALT+'Mismatched',ALT+'RandomHash'),(ALT+'AliasBit_MaxCut',ALT+'Mismatched')]
        if r['B']==6:comps.append((JOINT,JOINT+'_2bit'))
        rows=[]
        for a,b in comps:
            v=r['paired'][a+' - '+b]
            rows.append([short(a)+' − '+short(b),ci(v['psnr'],3),ci(v['lpips_alex']),ci(v['Embedding_MSE'],6)])
        sections.append(table(['Paired comparison','Δ PSNR [95% CI]','Δ LPIPS [95% CI]','Δ MSE [95% CI]'],rows))
    return '\n\n'.join(sections)

def by_cell(obj):
    rows=[]
    for c in obj['cases']:
        names=[CONT,POST,FROZEN,JOINT]
        if c['B']==6:names.append(JOINT+'_2bit')
        m=c['means']
        def best(metric):
            return short((min if metric in LOW else max)(m,key=lambda k:m[k][metric]))
        rows.append([label(c),c['dataset'],c['snr_db'],*[f"{m[n]['psnr']:.2f}" for n in names],
                   *([] if c['B']==6 else ['—']),best('psnr'),best('lpips_alex'),best('dinov2_cos')])
    return table(['Budget / channel','Set','dB','Continuous','Posterior','Frozen','Joint','Joint 2-bit','Best PSNR','Best LPIPS','Best DINO'],rows)

def main():
    obj=json.loads(DEST.read_text())
    assert obj['status']=='complete'
    chunks=['# AliasBit at 4 and 6 real symbols per token',Path('findings.md').read_text(),
        protocol(obj),'## Pooled results across six SNRs',
        'Continuous denotes direct latent regression. Posterior uses all B symbols for analog transmission. FrozenAnalog and JointFT use one graph bit unless marked 2bit. Alt denotes the independent encoder and receiver. In those rows, Mismatched uses the partition learned on the original encoder and MaxCut uses the alternate encoder’s own partition.',
        results(obj),'## Per-SNR results by dataset',
        'Numbers in the five method columns are PSNR in dB. Winners consider every evaluated variant, including the alternate encoder. They rank sample means without testing for significance. Full per-cell metrics and paired intervals are in the JSON.',
        by_cell(obj),Path('reproduce.md').read_text()]
    Path('report.md').write_text('\n\n'.join(chunks)+'\n')
if __name__=='__main__':main()
