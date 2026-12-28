"""Rebuild the three manuscript vector figures from the supplied numbers."""
import csv,sys,os
from pathlib import Path
os.environ.setdefault('SOURCE_DATE_EPOCH','1798300800')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from snapshot import extract,get,sources
base,math,figs=map(Path,sys.argv[1:])
stats=extract(base)
figs.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.6,'legend.fontsize':9.4,
 'axes.titlesize':11.4,'axes.titleweight':'semibold','axes.labelsize':10.2,'font.weight':'normal',
 'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#152c45','axes.edgecolor':'#566779',
 'text.color':'#152c45','xtick.color':'#27394c','ytick.color':'#27394c','axes.linewidth':.8,'lines.linewidth':1.65,
 'xtick.major.width':.7,'ytick.major.width':.7,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
 'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','pdf.compression':6,
 'mathtext.fontset':'dejavusans','axes.unicode_minus':True})
blue='#005B9A';rust='#B44815';green='#00745C';dark='#152c45'
marks=['o','s','^'];colors=[blue,rust,green];styles=['-','--','-.']
opts=[dict(color=c,marker=m,ls=s,ms=4.6,markeredgecolor='white',markeredgewidth=.6) for c,m,s in zip(colors,marks,styles)]
def split(axes,titles):
    for a,t in zip(axes,titles):
        a.set_title(t,loc='left',pad=7)
        a.grid(axis='y',lw=.65,color='#d5dfe6');a.set_axisbelow(True)
def save(f,k):
    f.savefig(figs/(k+'.pdf'),metadata={'Creator':'Matplotlib','Title':k})
    f.savefig(figs/(k+'.png'),dpi=240)
    plt.close(f)
def legend(f):
    f.legend([Line2D([],[],**z) for z in opts],sources,loc='lower center',ncol=3,bbox_to_anchor=(.53,-.002),handlelength=2,handletextpad=.5,columnspacing=1.6)
def envelope():
    raw=get(math/'tables/envelope.csv')
    f,(a,b)=plt.subplots(1,2,figsize=(6.55,3.22))
    f.subplots_adjust(left=.105,bottom=.205,top=.88,wspace=.35,right=.954)
    split([a,b],['A   Loss per active row','B   Total loss at N = 2m'])
    small=[u for u in raw if int(u['q'])<=12];x=np.arange(5,13)
    a.plot(x,[100*float(u['one_active_normalized']) for u in small],color=rust,marker='D',ms=4.5,ls='--',label='One row')
    a.plot(x,[100*float(u['pool_normalized']) for u in small],color=blue,marker='o',ms=5.5,mfc='white',mew=1.3,label='Pooled rows')
    a.set(xlim=(4.7,12.3),ylim=(9,27),xticks=[5,6,8,10,12],yticks=[10,15,20,25],ylabel='Loss (percentage points)',xlabel='Record alphabet size')
    a.legend(loc='lower right',borderaxespad=.15,handletextpad=.4,fontsize=9)
    x=np.arange(5,65537);d=(x-1)//2;y=50*(d-1)/(1+np.sqrt(2*d))**2
    b.set_xscale('log',base=2)
    b.axhline(25,color='#58697b',ls='--',lw=1.3)
    b.plot(x,y,color=blue)
    b.plot(x[-1],y[-1],marker='o',ms=5,color=blue)
    b.annotate('24.805',xy=(65536,y[-1]),xytext=(6800,19.7),fontsize=10,color=blue,arrowprops=dict(arrowstyle='-',color=blue,lw=1.1))
    b.set(xlim=(4,90000),ylim=(0,27),xticks=[8,64,1024,65536],yticks=[0,5,10,15,20,25],xlabel='Record alphabet size')
    b.set_xticklabels(['8','64','1,024','65,536'])
    save(f,'envelope')
def compact():
    f,(a,b)=plt.subplots(1,2,figsize=(6.55,3.47))
    f.subplots_adjust(left=.116,bottom=.263,top=.89,wspace=.4,right=.979)
    split([a,b],['A   Exact gap at a quota','B   Held-out accuracy'])
    for i,src in enumerate(sources):
        data=get(base/'discrete102/tables'/(src+'_frontier.csv'))
        x=np.array([float(z['quota']) for z in data]);y=np.array([float(z['gap']) for z in data])
        a.plot(x*100,y*100,**opts[i])
        rows=[z for z in get(base/'discrete102/tables'/(src+'_deploy_summary.csv')) if z['quota_fraction']]
        x=np.array([float(z['quota_fraction']) for z in rows]);v=np.array([[float(z['correct_'+k]) for z in rows] for k in ['gap','lo','hi']])*100
        ix=np.arange(len(x))>=0
        b.fill_between(100*x[ix],v[1,ix],v[2,ix],color=colors[i],lw=0,alpha=.11)
        b.plot(100*x[ix],v[0,ix],**opts[i])
    a.set(xlim=(9,52),xticks=[10,20,30,40,50],ylim=(-.025,.49),yticks=np.arange(0,.5,.1),xlabel='Minimum delivery (%)',ylabel='Joint minus switch (pp)')
    b.axhline(0,color=dark,lw=.8,zorder=1)
    b.set(xlim=(-1,101),xticks=[0,20,40,60,80,100],xlabel='Training target (% of max.)')
    legend(f);save(f,'compact')
def packet():
    f,(a,b)=plt.subplots(1,2,figsize=(6.55,3.52))
    f.subplots_adjust(left=.108,bottom=.265,top=.89,wspace=.42,right=.985)
    split([a,b],['A   Extra disagreements','B   Unique records'])
    for i,s in enumerate(stats):
        x=np.arange(5);ks=[1,2,3,4,8]
        m,l,h=np.array([[s[f'old_{k}_{v}'] for k in ks] for v in ['gap','lo','hi']])
        a.errorbar(x+(i-1)*.081,m,np.array([m-l,h-m]),**opts[i],elinewidth=1.1,capsize=2)
        val=[s[z+'_z'] for z in ('first','second','third','final')]
        b.plot(np.arange(1,5)+(i-1)*.032,val,**opts[i])
    a.set(xticks=range(5),xticklabels=['1','2','3','4','8'],ylim=(-.063,1.86),xlim=(-.3,4.3),yticks=np.arange(0,1.9,.4),ylabel='Per 1,000 queries',xlabel='Allowed fallback actions')
    b.set_yscale('log')
    b.set(xticks=range(1,5),yticks=[.5,1,2,5,10,20,50],yticklabels=['0.5','1','2','5','10','20','50'],ylim=(.38,75),xlim=(.8,4.2),xlabel='Attempt deadline')
    b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    legend(f);save(f,'packet')
for fn in [envelope,compact,packet]:fn()
