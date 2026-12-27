"""Static paper figures with source-image confidence intervals. See report.md for tables."""
from audit import OUTPUT
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
data=json.loads(OUTPUT.read_text())
res=data['results']
dev=data['predictions']['dev']
groups=data['experiments']
palette=['#005081','#AD4400','#007260','#793E85']
symbols=['o','s','^','D']
styles=['-','--','-.',':']
frame='frame_all_lt45'
mod='block_mod_pi_lt10'
binary='half_turn_binary_acc_lt90'
tv='tv_lower_bound'
K2='K_2_unit_pilots'
def metric(r,key,method='blind'):
    return r['methods'][method]['metrics'][key]
def curve(ax,rows,key,idx,label,method='blind',scale=1):
    x,y=zip(*[(a,metric(r,key,method)*scale) for a,r in rows])
    lo,hi=np.array([metric(r,'ci95',method)[key] for _,r in rows]).T*scale
    ax.vlines(x,lo,hi,lw=1.1,color=palette[idx],alpha=.76)
    ax.plot(x,y,label=label,color=palette[idx],ls=styles[idx],marker=symbols[idx],lw=1.3,ms=4.7,
            mfc='white' if idx%2 else palette[idx],mew=1.05)
    ax.set_xticks(x)
def panel(ax,letter,title,x,y,proportion=False):
    ax.set_title(letter+'   '+title,loc='left',weight='bold',pad=9)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if proportion: ax.set_ylim(-.035,1.045)
    ax.grid(axis='y',lw=.5,color='#DBE1E6')
    ax.set_axisbelow(True)
    ax.margins(x=.08)
def finish(fig,name):
    fig.savefig(name+'.svg',facecolor='white')
    fig.savefig(name+'.png',dpi=300,facecolor='white')
    Path("cache").mkdir(exist_ok=True)
    fig.savefig("cache/"+name+".png",dpi=120,facecolor="white")
    with Image.open(name+'.png') as img:
        print(name,img.size,img.info['dpi'])
        assert img.getextrema()[-1]==(255,255)
    plt.close(fig)
def cross():
    fig,axes=plt.subplots(1,2,figsize=(7.45,3.55))
    fig.subplots_adjust(left=.097,bottom=.255,right=.98,top=.89,wspace=.31)
    for i,title in enumerate(['Swin','Standard CNN','Odd CNN','SD1.5 VAE']):
        rows=[res[k] for k in groups['B1'][i*4:i*4+4]]
        for ax,idx,target in zip(axes,['Pi_Flip_SNR','Local_Curvature_Kappa'],[binary,mod]):
            x=[dev[v['dev_id']][idx] for v in rows]
            y=[metric(v,target) for v in rows]
            lo,hi=np.array([metric(v,'ci95')[target] for v in rows]).T
            ax.vlines(x,lo,hi,color=palette[i],lw=1)
            ax.scatter(x,y,s=[23,40,61,87],marker=symbols[i],edgecolors=palette[i],facecolors='none',lw=1.25,label=title)
    panel(axes[0],'A','Sign discrimination','Dev flip mean / SD','Test binary accuracy')
    panel(axes[1],'B','Local precision','Dev curvature mean / SD','Test fraction within 10° mod π',True)
    axes[0].set_ylim(.40,1.05)
    axes[0].axhline(.5,color='#717780',lw=.7,ls='--')
    axes[1].axhline(.9,color='#717780',lw=.7,ls='--')
    for ax in axes: ax.axvline(1.,color='#717780',lw=.9,ls=':')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.036),ncol=4,handletextpad=.35)
    finish(fig,'b1_forecasts')
def phase():
    fig,axes=plt.subplots(2,2,figsize=(7.45,5.35),layout='constrained')
    ax,b,c,d=axes.flat
    rows=sorted([(res[k]['snr_db'],res[k]) for k in groups['B2'] if res[k]['k_ch']==32])
    panel(ax,'A','Direction at k = 32','SNR (dB)','Block statistic',True)
    curve(ax,rows,binary,0,'Binary accuracy')
    curve(ax,rows,tv,1,'TV witness')
    ax.legend(loc='lower right')
    panel(b,'B','Precision at k = 32','SNR (dB)',r'$K_2$ (unit pilot equivalents)')
    curve(b,rows,K2,2,'K2')
    b.set_ylim(bottom=0)
    panel(c,'C','Joint reliability at k = 32','SNR (dB)','Frame success',True)
    curve(c,rows,frame,0,'All <45°')
    curve(c,rows,'frame_all_lt10',1,'All <10°')
    c.legend(loc='lower right')
    panel(d,'D','Rate at fixed block count','Real channels k','All four blocks <45°',True)
    d.set_xscale('log',base=2)
    for i,db in enumerate([4,7]):
        arr=sorted([(res[k]['k_ch'],res[k]) for k in groups['B2'] if res[k]['snr_db']==db])
        curve(d,arr,frame,i,str(db)+' dB')
    d.set_xticks([16,32,64],['16','32','64'])
    d.set_xlim(14.3,71.5)
    d.legend(loc='lower right')
    finish(fig,'b2_phase')
def scaling():
    fig,axes=plt.subplots(2,2,figsize=(7.45,5.35),layout='constrained')
    for row,(grp,title) in enumerate([('B3_fixed_total','4,096 symbols per frame'),('B3_fixed_block','512 symbols per block')]):
        for col,(key,lab) in enumerate([(frame,'All blocks <45°'),(mod,'Blocks within 10° mod π')]):
            ax=axes[row,col]
            panel(ax,'ABCD'[row*2+col],title,'Number of blocks G',lab,True)
            ax.set_xscale('log',base=2)
            for i,packing in enumerate(['tile','stride']):
                arr=sorted([(res[k]['G'],res[k]) for k in groups[grp] if res[k]['packing']==packing])
                curve(ax,arr,key,i,['Tiles','Stride'][i])
            ax.set_xticks([r[0] for r in arr],[str(r[0]) for r in arr])
            ax.set_xlim(arr[0][0] / 1.14,arr[-1][0] * 1.14)
            if row==0 and col==0: ax.legend(loc='lower left')
    finish(fig,'b3_scaling')
with plt.rc_context({'font.size':8.4,'axes.titlesize':9.4,'axes.titlecolor':'#172B3D','axes.labelcolor':'#172B3D',
                     'xtick.color':'#283D50','ytick.color':'#283D50','axes.spines.right':False,
                     'axes.spines.top':False,'axes.edgecolor':'#647380','legend.frameon':False,
                     'legend.fontsize':8,'svg.fonttype':'none','svg.hashsalt':'r2b'}):
    cross()
    phase()
    scaling()
