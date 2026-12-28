"""Render the prespecified and vanishing quota curves from Theorem 8."""
from pathlib import Path
import os,sys
os.environ.setdefault('SOURCE_DATE_EPOCH','1798300800')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'math'))
from curve import pieces,cuts
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.6,'legend.fontsize':9.3,
 'axes.titlesize':11.4,'axes.titleweight':'semibold','axes.labelsize':10.2,
 'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#152c45','axes.edgecolor':'#566779',
 'text.color':'#152c45','xtick.color':'#27394c','ytick.color':'#27394c','axes.linewidth':.8,'lines.linewidth':1.65,
 'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans','axes.unicode_minus':True})
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
fig,(a,b)=plt.subplots(1,2,figsize=(6.55,3.38))
fig.subplots_adjust(left=.101,bottom=.264,top=.88,wspace=.29,right=.967)
sets=[(16,'#B44815','-.'),(256,'#00745C',':'),(65536,'#005B9A','-')]
for ax,label in [(a,'A   Rare records'),(b,'B   All delivery targets')]:
    ax.set_title(label,loc='left',pad=7);ax.set_ylim(-.55,26.25)
    ax.set_yticks([0,5,10,15,20,25]);ax.grid(axis='y',lw=.65,color='#d5dfe6');ax.set_axisbelow(True)
a.set_ylabel('Loss (percentage points)')
for q,c,style in sets:
    d=(q-1)//2
    z=np.sort(np.r_[np.geomspace(.06,min(q,24),800),np.array(cuts(d))*q])
    z=z[(z>=.06)&(z<=24)]
    a.plot(z,[100*pieces(d,x/q) for x in z],color=c,ls=style,lw=2.12)
    u=np.sort(np.r_[0,np.geomspace(.000001,1,1000),cuts(d)])
    b.plot(u*100,[100*pieces(d,x) for x in u],color=c,ls=style,lw=2.02)
z=np.geomspace(.06,24,600)
a.plot(z,np.where(z<=1,12.5*z,25-12.5/z),color='#162739',ls='--',lw=1.4)
a.plot(1,12.5,'o',color='#162739',ms=5)
a.annotate('12.5',xy=(1,12.5),xytext=(.16,15.15),size=9.8,arrowprops={'arrowstyle':'-','color':'#162739','lw':.95})
a.set_xscale('log');a.set(xlim=(.06,24),xticks=[.1,.25,1,4,16],xlabel=r'Scaled delivery  $qu$')
a.set_xticklabels(['0.1','0.25','1','4','16']);a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
b.set(xlim=(-2,102),xticks=[0,25,50,75,100],xlabel='Minimum delivery (%)')
fig.legend([Line2D([0],[0],color=c,ls=s,lw=2) for _,c,s in sets]+[Line2D([0],[0],color='#162739',ls='--',lw=1.4)],
    [r'$q=16$',r'$q=256$',r'$q=65{,}536$','Limit in A'],loc='lower center',ncol=4,bbox_to_anchor=(.525,-.002),handlelength=2.3,handletextpad=.52,columnspacing=1.22)
fig.savefig(out/'quota.pdf',metadata={'Creator':'Matplotlib','Title':'Fixed delivery'})
fig.savefig(out/'quota.png',dpi=240);plt.close(fig)
