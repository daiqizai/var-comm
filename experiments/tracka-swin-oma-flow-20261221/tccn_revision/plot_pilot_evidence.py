"""Replot the paper's existing results (no network and no training).
Python 3.10+ and reportlab. Run locally with 'python plot_pilot_evidence.py'.
To rebuild CSVs, pass --results <experiment folder>/results.
Source: daiqizai/var-comm, 73cd9604f65ff4ba9a944c809aafc4100e0ba12d.
"""
import argparse,csv,json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab

HERE=Path(__file__).resolve().parent
SETS=['Kodak24','ImageNet_Ext200','COCO2017_Val200']
CH=['C1','C2','C3','C4','C5']
LABELS=['AWGN','Rapp PA','Impulsive','I/Q imbalance','Stale CQI']
SNR=[10,12,8,10,4]
FILE=HERE/'pilot_contrasts.csv'
GFILE=HERE/'gate_activity.csv'
PFILE=HERE/'matched_controls.csv'

def savecsv(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.9g') if isinstance(v,float) else v for k,v in row.items()})

def readcsv(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def extract(source):
    v=json.loads((source/'results_v32_round2_complete.json').read_text(encoding='utf-8'))
    v1=json.loads((source/'results_v3_multiseed_complete.json').read_text(encoding='utf-8'))
    result=[]; gates=[]; controls=[]
    for ic,ch in enumerate(CH):
        for d in SETS:
            a=v['core_v32'][d][ch]
            e=v['n1_factorial_effects'][d][ch]
            def m(key): return a[key][0][0]
            gauss=v1['core'][d][ch]['RawGauss-ICL'][0][0]
            z0,z1,c0,c1,w,u=map(m,['ICL_ZC_Raw','ICL_ZC_Scram','ICL_Chu4_Raw','ICL_Chu4_Scram',
                                  'WLDA_Chu4_Scram','R4_Chu1_WLDA'])
            row=dict(channel=ch,condition=LABELS[ic],snr_db=SNR[ic],dataset=d,
                     gauss_icl_raw=gauss,zc_icl_raw=z0,zc_icl_qpsk=z1,chu4_icl_raw=c0,
                     chu4_icl_qpsk=c1,chu4_wlda_qpsk=w,chu1_wlda_qpsk=u,
                     raw_icl_chu4_minus_gaussian=c0-gauss,matched_wlda_chu4_minus_chu1=w-u,
                     gap_to_best_of_four_icl_cells=max(z0,z1,c0,c1)-c1)
            for name,k,delta in [('pilot','ICL_pilot_given_raw',c0-z0),
                                 ('scramble','ICL_scram_given_chu4',c1-c0),
                                 ('receiver','Matched_WLDA_minus_ChuICL',w-c1)]:
                vals=e[k]
                assert abs(delta-vals[0])<.00006
                for key,val in zip(('delta','bca_lo','bca_hi','t_lo','t_hi','p_raw','p_holm'),vals,strict=True):
                    row[name+'_'+key]=val
            result.append(row)
        z=v['n1_gate_scrambling_diagnostic'][ch]
        gate=dict(channel=ch,condition=LABELS[ic],snr_db=SNR[ic],dataset='Kodak24')
        for tag,label in [('raw','Chu4_Raw_WLDA'),('qpsk','Chu4_Scram_WLDA')]:
            for k in ['active_frac','sat_frac','gate_mean','smoothing_mean']:
                gate[tag+'_'+k]=z[label][k]
        gates.append(gate)
    for domain,idbo,source0,key in [('SC',1,v['n2_pa_empirical'],'diff_Chu4_minus_Chu1_WLDA'),
                                     ('OFDM',None,v['n4_ofdm_contrasts'],'Trained_Chu4_minus_Trained_Chu1')]:
        for label,value in source0.items():
            if domain=='OFDM' and label=='C2':continue
            ibo=idbo if domain=='SC' else (0 if label=='OFDM_Rapp0' else ('' if label=='OFDM_IQ' else 1))
            val=(value if domain=='OFDM' else value['ibo1'])[key]
            row=dict(dataset='Kodak24',domain=domain,condition=label,ibo_db=ibo,receiver='WL-DA',
                     contrast='Chu4 minus Chu1',prior='standard')
            row.update(dict(zip(('delta','bca_lo','bca_hi','t_lo','t_hi','p_raw'),val,strict=True)))
            controls.append(row)
    savecsv(FILE,result);savecsv(GFILE,gates);savecsv(PFILE,controls)

def fonts():
    for directory,reg,bld in [('C:/Windows/Fonts','arial.ttf','arialbd.ttf'),
              ('/usr/share/fonts/truetype/liberation2','LiberationSans-Regular.ttf','LiberationSans-Bold.ttf'),
              (Path(reportlab.__file__).parent/'fonts','Vera.ttf','VeraBd.ttf')]:
        if all((Path(directory)/k).exists() for k in [reg,bld]):
            for name,file in [('R',reg),('B',bld)]:
                pdfmetrics.registerFont(TTFont(name,str(Path(directory)/file)))
            return
    raise RuntimeError('Set an installed TrueType font pair in fonts().')

def render():
    fonts()
    rows=readcsv(FILE); gates=readcsv(GFILE)
    assert len(rows)==15 and len(gates)==5
    table={(row['dataset'],row['channel']):row for row in rows}
    W,H=515.5,199
    pdf=canvas.Canvas(str(HERE/'pilot_evidence.pdf'),pagesize=(W,H))
    pdf.setTitle("Pilot and scrambling effects in ICL and WL-DA gate activity")
    pdf.setAuthor("Analysis of released experimental results")
    ink='#122B40';gray='#43596B';rule='#B6C5CC';shade='#F1F5F7';axis='#718491'
    colors=['#006B66','#C55113','#3A5AA7']
    def txt(x,y,t,size=7.7,col=ink,align='left',bold=False):
        pdf.setFont('B' if bold else 'R',size);pdf.setFillColor(HexColor(col))
        {'left':pdf.drawString,'center':pdf.drawCentredString,'right':pdf.drawRightString}[align](x,H-y,t)
    def ln(x1,y1,x2,y2,col=rule,sw=.5):
        pdf.setStrokeColor(HexColor(col));pdf.setLineWidth(sw);pdf.line(x1,H-y1,x2,H-y2)
    def rect(x,y,w,h,col):
        pdf.setFillColor(HexColor(col));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
    def point(x,y,i,filled,col,r=1.95):
        pdf.setFillColor(HexColor(col if filled else '#FFFFFF'))
        pdf.setStrokeColor(HexColor(col));pdf.setLineWidth(.82)
        if i==0:pdf.circle(x,H-y,r,stroke=1,fill=1)
        elif i==1:pdf.rect(x-r,H-y-r,2*r,2*r,stroke=1,fill=1)
        else:
            p=pdf.beginPath();p.moveTo(x,H-y+r*1.25);p.lineTo(x-1.19*r,H-y-r*.92)
            p.lineTo(x+1.19*r,H-y-r*.92);p.close();pdf.drawPath(p,fill=1,stroke=1)
    ys=[41+25*i for i in range(5)]
    for i,t in enumerate(ys):
        if i%2==1:rect(0,t-12.5,W,25,shade)
        txt(2,t-.6,LABELS[i],7.85,ink,bold=True)
        txt(2,t+8,'SNR '+str(SNR[i])+' dB',7.1,gray)
    txt(2,10,'Link',8.5,bold=True);txt(2,21,'Test point',7.2,gray)
    for l,r,k,head,sub in [(70,221,'pilot','(a)  Pilot bank in ICL','Chu-4R vs. ZC, no scrambling'),
                            (239,390,'scramble','(b)  Scrambling in ICL','QPSK vs. raw, fixed Chu-4R')]:
        txt((l+r)/2,10,head,8.6,ink,'center',True);txt((l+r)/2,21,sub,7.35,gray,'center')
        def X(z):return l+(r-l)*(z+.065)/.565
        for z in [-.05,0,.1,.2,.3,.4,.5]:
            x=X(z)
            ln(x,28.5,x,153.5,axis if not z else rule,.75 if not z else .32)
            txt(x,163.2,'0' if not z else ('−.05' if z<0 else f'{z:.1f}'),7.3,gray,'center')
        ln(l,153.5,r,153.5,axis)
        txt((l+r)/2,174,'PSNR difference (dB)',7.7,ink,'center')
        for ic,ch in enumerate(CH):
            for i,ds in enumerate(SETS):
                row=table[ds,ch]
                val,lo,hi,p=[float(row[k+'_'+v]) for v in ['delta','bca_lo','bca_hi','p_holm']]
                assert -.065<=lo<=val<=hi<=.5
                y=ys[ic]+(i-1)*6.9;col=colors[i]
                ln(X(lo),y,X(hi),y,col,1.08)
                for z in [lo,hi]:ln(X(z),y-1.55,X(z),y+1.55,col,.72)
                point(X(val),y,i,p<.05,col)
    ln(405,1,405,174,rule,.6)
    txt(461,10,'(c)  WL-DA on Kodak24',8.45,ink,'center',True)
    txt(435,21,'Raw',7.65,gray,'center',True);txt(488,21,'QPSK',7.65,gray,'center',True)
    for j,g in enumerate(gates):
        assert g['channel']==CH[j]
        for x,tag in [(435,'raw'),(488,'qpsk')]:
            val=float(g[tag+'_active_frac'])
            txt(x,ys[j]+1.3,('100' if val==1 else f'{val*100:.2f}'),8.3,ink,'center',tag=='qpsk')
            rect(x-20,ys[j]+5.5,40,2.45,'#DAE3E9')
            if val:rect(x-20,ys[j]+5.5,val*40,2.45,gray if tag=='raw' else colors[0])
    ln(411,153.5,512,153.5,axis)
    txt(461,164.3,'Frames with a positive',7.6,ink,'center')
    txt(461,173.9,'WL gate (%)',7.6,ink,'center')
    ln(0,28.5,W,28.5,axis,.64);ln(0,180.5,W,180.5,rule,.55)
    for i,(x,n) in enumerate([(6,'Kodak24'),(73,'ImageNet-Ext200'),(167,'COCO-Val200')]):
        point(x,191,i,True,colors[i],2.2);txt(x+6,193.5,n,7.5)
    ln(244,191,261,191,ink,.82)
    for x in [244,261]:ln(x,188.7,x,193.3,ink,.8)
    txt(266,193.5,'95% BCa CI',7.5)
    point(328,191,0,True,ink,2.1);txt(335,193.5,'Holm p < 0.05',7.5)
    point(418,191,0,False,ink,2.1);txt(425,193.5,'Holm p ≥ 0.05',7.5)
    pdf.showPage();pdf.save()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path)
    args=p.parse_args()
    if args.results:extract(args.results)
    render()
