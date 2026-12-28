"""R16-C1. Run once from this directory with frozen_visual_py310/bin/python."""
import os
import sys
import time
import resource

wall0 = time.monotonic()
def cpu():
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + c.ru_utime + c.ru_stime

ROOT = os.path.abspath(os.path.dirname(__file__))
assert os.getcwd() == ROOT and __debug__
PROJECT = os.path.dirname(os.path.dirname(ROOT))
CACHE = os.path.dirname(PROJECT) + '/.semcom_lead_cache'
MAN = PROJECT + '/rounds/R14/manifests/wisdm_r14_manifest.json'
REF = PROJECT + '/experiments/R14-P1_preisach_hysteresis/'
HAR = CACHE + '/datasets_r7/uci_har/UCI HAR Dataset/train/'
HAR_FILES = ['subject_train.txt', 'y_train.txt'] + [
    f'Inertial Signals/{a}_acc_{axis}_train.txt' for a in ('total','body') for axis in 'xyz']
RAW = CACHE + '/datasets_r14/wisdm/raw_phone/wisdm-dataset/raw/phone/accel/'
allowed = {MAN, REF+'run_r14_p1.py', REF+'thresholds.json',
           *(RAW+f'data_{i}_accel_phone.txt' for i in range(1600,1651))}
events = []
def firewall(event,args):
    if event not in ('open','os.stat','os.lstat','os.listdir','os.scandir','os.chdir'):
        return
    if not args or not isinstance(args[0], (str,bytes)):
        return
    path = os.path.abspath(os.fsdecode(args[0]).replace('\\','/'))
    s = path.lower()
    # Deny by default across the entire data cache and project, including
    # partitions whose filenames do not contain any obvious marker.
    if (any(k in s for k in ('confirm','locked','uci har dataset/test','gowalla',
            'loc-gowalla_totalcheckins.txt.gz','playroom','recycle','teddy','vintage',
            'cord-v2-test100','funsd-te50','fsdd-hold','/test/')) or
        (path.startswith((CACHE+'/', PROJECT+'/')) and path not in allowed
         and path != ROOT and not path.startswith(ROOT+'/'))):
        events.append((event,path))
        raise PermissionError(path)

sys.addaudithook(firewall)
def guard(fn, name):
    def guarded(path,*a,**kw):
        if not isinstance(path,int):
            firewall(name,(os.fspath(path),))
        return fn(path,*a,**kw)
    return guarded

import posix
for key in ('stat','lstat'):
    setattr(os,key,guard(getattr(os,key),'os.'+key))
    setattr(posix,key,getattr(os,key))
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', TMPDIR=CACHE+'/tmp')
core = min(os.sched_getaffinity(0))
os.sched_setaffinity(0,{core})
import ast
import csv
import ctypes as ct
import hashlib
import json
import math
import signal
import subprocess
from pathlib import Path
import numpy as np

signal.alarm(70)
resource.setrlimit(resource.RLIMIT_CPU,(90,91))
N = 2048*496
B = 20000
seed = 160404
sha = lambda b: hashlib.sha256(b).hexdigest()
th = np.array(json.loads(Path(REF+'thresholds.json').read_text()))
lo,hi = np.triu_indices(32,1)
def ranks(x):
    return np.searchsorted(th,x).astype(np.uint8)

manifest = json.loads(Path(MAN).read_text())
ref = Path(REF+'run_r14_p1.py').read_text()
# Import only R14's pure CPU definitions. Never execute its launch or GPU setup.
defs = [n for n in ast.parse(ref).body if isinstance(n,ast.FunctionDef) and
        n.name in ('extract','grid','context','boundary','binary','mask','trace')
        or isinstance(n,ast.ClassDef) and n.name in ('AC','Direct')]
exec(compile(ast.Module(body=defs,type_ignores=[]),REF+'run_r14_p1.py','exec'))
on = [mask(hi<q) for q in range(33)]
keep = [mask((lo<q)&(hi>=q)) for q in range(33)]
adj = [0]+[mask((lo==q-1)&(hi==q)) for q in range(1,32)]+[0]
half,quarter,full = 1<<31,1<<30,1<<32
steps = (1,2,3,4,5,6,8,10,12,16)
modes = [(1,33)]+[(s,k) for s in steps for k in (2,3,4,5,7,9,13,17,33) if (s,k)!=(1,33)]
audit = []
def wisdm(split,start,stop,n):
    ids,vals = [],[]
    assert manifest['splits'][split]==list(range(start,stop))
    for i in range(start,stop):
        log,v = extract(i)
        assert log['split']==split
        audit.append(log)
        if log['eligible']:
            ids.append(i)
            vals.append(v)
    assert len(ids)==n
    return ids,np.asarray(vals)

def fit(train,k):
    z = train.reshape(-1,8)
    init = np.random.default_rng(14003+k).choice(len(z),k,replace=False)
    cent = z[init]
    prev = None
    for it in range(35):
        d = (z*z).sum(1,keepdims=True)+(cent*cent).sum(1)-2*(z@cent.T)
        a = d.argmin(1)
        if it and np.array_equal(a,prev):
            break
        prev = a
        count = np.bincount(a,minlength=k)
        new = np.stack([np.bincount(a,v,minlength=k) for v in z.T],1)/np.maximum(count[:,None],1)
        empty = count==0
        if empty.any():
            new[empty] = z[np.argsort(-d[np.arange(len(z)),a],kind='stable')[:empty.sum()]]
        cent = new
    return np.ascontiguousarray(cent)

# Compile from stdin to anonymous memory. No temporary or build files.
kernel = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <limits.h>
typedef uint8_t byte;
typedef struct {uint64_t w[8];} Bank;
static Bank on[2][33],keep[2][33],adj[33];
static double th[32],book[256][8],top;
static byte vq[2][256][8];
static int grid[10][FRAME],ng[10],mode_s[90],mode_k[90];
static int steps[10]={1,2,3,4,5,6,8,10,12,16};
static const double delta[10]={.5,1.,1.5,2.,3.,4.,6.,8.,10.,12.};
static long long ops[3];
// Semantic kernel counts, not instructions. Integer, table and FP operations.
#define OPS(i,t,f) do{ops[0]+=(i);ops[1]+=(t);ops[2]+=(f);}while(0)
static inline int clamp(int r){return r<0?0:r>32?32:r;}
static inline int rankof(double x){
    int a=0,b=32;
    while(a<b){int m=(a+b)/2;if(th[m]<x)a=m+1;else b=m;}
    return a;
}
static inline Bank update(Bank s,int q,int eq){
    for(int i=0;i<8;i++)s.w[i]=on[eq][q].w[i]|(s.w[i]&keep[eq][q].w[i]);
    return s;
}
static inline int dist(Bank a,Bank b){
    int d=0;
    for(int i=0;i<8;i++)d+=__builtin_popcountll(a.w[i]^b.w[i]);
    return d;
}
static inline int bit(Bank s,int i){return (s.w[i/64]>>(i%64))&1;}
static int boundary(int r,Bank s){
    if(r==0||r==32)return r==32?31:0;
    return r-1+bit(s,(r-1)*(64-r)/2);
}
void init(double *threshold,double *cb,byte *books,double peak){
    memcpy(th,threshold,sizeof(th));memcpy(book,cb,sizeof(book));
    memcpy(vq,books,sizeof(vq));top=peak;
    for(int e=0;e<2;e++)for(int q=0;q<=32;q++){
        int i=0;
        for(int a=0;a<32;a++)for(int b=a+1;b<32;b++,i++){
            int l=e?(a+b+(a+b>31))/2:a, h=e?l:b;
            if(q>h)on[e][q].w[i/64]|=1ULL<<(i%64);
            if(q>l && q<=h)keep[e][q].w[i/64]|=1ULL<<(i%64);
        }
    }
    for(int i=0;i<10;i++){
        int n=ng[i]=1+((FRAME-1)+steps[i]-1)/steps[i];
        for(int j=0;j<n;j++)grid[i][j]=lrint(j*((FRAME-1.0)/(n-1)));
    }
    int ks[]={2,3,4,5,7,9,13,17,33},m=1; mode_k[0]=33;
    for(int i=0;i<10;i++)for(int j=0;j<9;j++)if(i||j!=8){
        mode_s[m]=i;mode_k[m++]=ks[j];
    }
}
// MSB-first, fixed 128 bytes per episode. Python checks byte transport,
// decoded traces and deterministic replay, including padding.
typedef struct {byte data[FRAME/8];int p;} Wire;
static void put(Wire *w,int v,int n){
    for(int j=n-1;j>=0;j--){
        int i=w->p++;
        if(i<FRAME)w->data[i/8]|=((v>>j)&1)<<(7-i%8);
    }
}
static unsigned get(Wire *w,int n){
    unsigned v=0;
    while(n--){
        int i=w->p++;
        v=2*v+(i<FRAME?((w->data[i/8]>>(7-i%8))&1):0);
    }
    return v;
}
static int field(Wire *w,int enc,int v,int n){
    if(enc){put(w,v,n);return v;}
    return get(w,n);
}
static void play(byte *r,Bank *out){
    Bank s={0};
    for(int i=0;i<FRAME;i++)out[i]=s=update(s,r[i],0);
    OPS((16*FRAME),(16*FRAME),0);
}
static int score(byte *r,Bank *truth){
    Bank s={0};int cost=0;
    for(int i=0;i<FRAME;i++)cost+=dist(s=update(s,r[i],0),truth[i]);
    OPS((40*FRAME),(16*FRAME),0);return cost;
}
enum {STATE,LOCAL,WAVE,RVQ,PEAK,EQSTATE,EQBLIND,SQ1,SQ2,SQ4,DEAD,DPCM1,DPCM2,
      RANK5,SNAP,FRONT,RLE,EXACTAC,EQUIVAC,RICE,PWL};
static int choose(int m,int param,const double *x,byte *q,Bank *y,Bank s){
    int best=INT_MAX,idx=0,eq=m==EQSTATE;
    double low=1e100,xmin=0,xmax=0;
    if(m==PEAK){
        xmin=xmax=x[0];
        for(int j=1;j<8;j++){xmin=fmin(xmin,x[j]);xmax=fmax(xmax,x[j]);}
    }
    for(int k=0;k<256;k++){
        byte *r=vq[m==RVQ][k];
        if(m==WAVE||m==PEAK){
            double d=0,a=book[k][0],b=a;
            for(int j=0;j<8;j++){
                double u=book[k][j],e=x[j]-u;d+=e*e;
                if(m==PEAK){a=fmin(a,u);b=fmax(b,u);}
            }
            if(m==PEAK)d+=param*((a-xmin)*(a-xmin)+(b-xmax)*(b-xmax));
            if(d<low){low=d;idx=k;}
        }else{
            int d=0;Bank z=s;
            for(int j=0;j<8;j++){
                if(m==LOCAL)d+=abs(q[j]-r[j]);
                else if(m==EQBLIND)d+=dist(on[1][r[j]],y[j]);
                else {z=update(z,r[j],eq);d+=dist(z,y[j]);}
            }
            if(d<best){best=d;idx=k;}
        }
    }
    if(m==PEAK||m==WAVE)OPS(0,2048,256*(m==PEAK?48:25));
    else if(m==LOCAL)OPS(6400,2048,0);
    else if(m==EQBLIND)OPS(2048*24+256,2048*9,0);
    else OPS(2048*40+256,2048*17,0);
    return idx;
}

// Cumulative TRAIN weights conditional on last reconstruction and trend.
// The next-state outcomes are nested, so cardinality is an exact L1 coordinate.
static int weight[3][3][33][34];
static byte median[3][3][33][33][33];
void set_weights(int *src){
    memcpy(weight,src,sizeof(weight));
    for(int h=0;h<3;h++)for(int t=0;t<3;t++)for(int r=0;r<33;r++)
    for(int i=0;i<33;i++)for(int j=i;j<33;j++){
        int *w=weight[h][t][r],a=i;
        while(2*w[a+1]<w[i]+w[j+1])a++;
        median[h][t][r][i][j]=a;
    }
}
static void scalar(int h,int dead,int last,int trend,Bank s,int *cand){
    int k=1<<(1<<h),*w=weight[h][trend][last];
    int x[33],wx[34]={0},cost[33][33],dp[17][34],back[17][34];
    byte (*med)[33]=median[h][trend][last];
    for(int i=0;i<33;i++){
        x[i]=dist(update(s,i,0),(Bank){0});
        wx[i+1]=wx[i]+x[i]*(w[i+1]-w[i]);
    }
    int count=0;
    for(int i=0;i<33;i++)for(int j=i;j<33;j++){
        if(k==2 && i && j!=32)continue;
        int a=dead&&i<=last&&last<=j?last:med[i][j];
        cost[i][j]=x[a]*(w[a]-w[i])-wx[a]+wx[i]+wx[j+1]-wx[a]-x[a]*(w[j+1]-w[a]);
        count++;
    }
    for(int j=1;j<=33;j++)dp[1][j]=cost[0][j-1],back[1][j]=0;
    int trials=0;
    for(int b=2;b<=k;b++)for(int j=b==k?33:b;j<=33-k+b;j++){
        int best=INT_MAX,ix=0;
        for(int i=b-1;i<j;i++){
            int d=dp[b-1][i]+cost[i][j-1];
            if(d<best){best=d;ix=i;}
        }
        trials+=j-b+1;
        dp[b][j]=best;back[b][j]=ix;
    }
    for(int b=k,j=33;b;b--){
        int i=back[b][j];
        cand[b-1]=dead&&i<=last&&last<j?last:med[i][j-1];j=i;
    }
    OPS(33*35+10*count+2*trials,33*17+count+2*trials,0);
}
static int sb[3][32],nearest[3][496];
void bank_map(int h,int *choice,int *owner){
    memcpy(sb[h],choice,(8<<h)*sizeof(int));
    memcpy(nearest[h],owner,496*sizeof(int));
}
static void online(int m,int p,int enc,Wire *w,byte *q,Bank *y,Bank *out,double *x){
    Bank src={0};
    int last=0,trend=1,run=0;
    Bank s={0};
    if(m==SNAP){
        int n=8<<p;
        for(int i=0;i<FRAME;i+=n){
            unsigned v=0;
            if(enc){ for(int j=(i?i-n+1:0);j<=i;j++)src=update(src,rankof(x[j]),0); }
            if(enc)for(int j=0;j<n;j++)v|=(unsigned)bit(src,sb[p][j])<<j;
            unsigned a=(unsigned)field(w,enc,v,n);
            s=(Bank){0};
            for(int j=0;j<496;j++)s.w[j/64]|=(uint64_t)((a>>nearest[p][j])&1)<<(j%64);
            for(int j=i;j<i+n;j++)out[j]=s;
            OPS(496*4+enc*4*n,496+enc*n,0);
        }
        return;
    }
    if(m==FRONT||m==RANK5||m==RLE){
        int end=0;
        for(int i=0;i<FRAME;i++){
            if(m==RLE && i%32==0){
                // Deterministic implicit padding once the window closes.
                if(i)w->p=i;
                end=i+32;
            }
            int send=m==RLE ? w->p+6<=end : (i%5==0 && i<(FRAME/5*5));
            if(enc&&send)q[i]=rankof(x[i]);
            if(send&&m==RLE)send=field(w,enc,enc&&abs(q[i]-last)>=p,1);
            if(send){
                int b=boundary(last,s),v=0;
                if(enc)v=m==RANK5?(q[i]>31?31:q[i]):q[i]-(q[i]>b);
                v=field(w,enc,v,5);
                last=m==RANK5?v:v+(v>b);
                s=update(s,last,0);
                OPS(23,17,0);
            }
            out[i]=s;
        }
        return;
    }
    int h=m==SQ4?2:(m==SQ2||m==DEAD||m==DPCM2),L=1<<h,K=1<<L;
    for(int i=0;i<FRAME;i+=L){
        int cand[16],a=0;
        if(enc)for(int j=0;j<L;j++)y[i+j]=src=update(src,rankof(x[i+j]),0);
        if(m==DPCM1||m==DPCM2){
            int d=p%100+(p/100)*(run>2?2:run);
            for(int j=0;j<K;j++)cand[j]=clamp(last+(2*j+1-K)*d);
            OPS(5+K*6,0,0);
        }else scalar(h,m==DEAD,last,trend,s,cand);
        if(enc){
            int best=INT_MAX;
            for(int j=0;j<K;j++){
                Bank z=update(s,cand[j],0);int d=0;
                for(int u=0;u<L;u++)d+=dist(z,y[i+u]);
                if(d<best){a=j;best=d;}
            }
            OPS(K*(17+24*L),K*16,0);
        }
        a=field(w,enc,a,L);
        int r=cand[a],dir=1+(r>last)-(r<last);
        run=dir==trend?run+1:1;trend=dir;last=r;
        s=update(s,r,0);
        for(int j=0;j<L;j++)out[i+j]=s;
        OPS(22,16,0);
    }
}
// Historical coding families, framed independently per FRAME samples.
typedef struct {int *cdf,order;} Model;
static Model model[2][90];
void bind_model(int eq,int m,int order,int *cdf){
    model[eq][m]=(Model){cdf,order};
}
static void expand(int si,int interp,int n,int *val,double scale,int raw,byte *r){
    int *pos=grid[si],a=0;
    for(int i=0;i<FRAME;i++){
        if(i>pos[a+1])a++;
        int l=pos[a],h=pos[a+1];
        double x=val[a]*scale,y=val[a+1]*scale;
        double v=interp?x+(y-x)/(h-l)*(i-l):(i-l<=h-i?x:y);
        r[i]=raw?rankof(v):lrint(v);
    }
    OPS(FRAME*(raw?18:3),FRAME*(raw?7:2),FRAME*(2+4*interp+(raw?5:1)));
}
static int ac(int eq,int m,int enc,Wire *w,byte *q,int *val){
    int si=mode_s[m],K=mode_k[m],n=ng[si],ord=model[eq][m].order;
    int prev=0,last=0,r=0;
    Bank s={0};
    if(enc)put(w,m?128+m-1:0,m?8:1);
    for(int i=0;i<2;i++){
        int a=enc?q[grid[si][i]]*K/33:0;
        r=val[i]=field(w,enc,(2*a+1)*33/(2*K),6);
        a=r*K/33;prev=last;last=a;s=update(s,r,0);
    }
    uint64_t low=0,high=4294967295ULL,code=0;
    int pending=0;
    if(!enc)code=(unsigned)get(w,32);
    for(int i=2;i<n;i++){
        int d=last-prev;
        int c=ord==1?last:ord==2?prev*33+last:((d< -3?-3:d>3?3:d)+3)*33+last;
        int *cdf=model[eq][m].cdf+c*(K+1);
        int b=boundary(r,s),merge=-2,j=b*K/33;
        if(eq && j+1<K && (2*j+1)*33/(2*K)==b && (2*j+3)*33/(2*K)==b+1)merge=j;
        uint64_t width=high-low+1;
        int a=0;
        if(enc)a=q[grid[si][i]]*K/33;
        else{
            int target=((code-low+1)*cdf[K]-1)/width;
            while(a<K-1&&cdf[a+1]<=target)a++;
            OPS(a+1,a+1,0);
        }
        if(a==merge+1)a--;
        high=low+width*cdf[a+1+(a==merge)]/cdf[K]-1;
        low+=width*cdf[a]/cdf[K];
        while(1){
            uint64_t sub;
            if(high<2147483648ULL)sub=0;
            else if(low>=2147483648ULL)sub=2147483648ULL;
            else if(low>=1073741824ULL && high<3221225472ULL)sub=1073741824ULL;
            else break;
            if(!enc)code=2*(code-sub)+get(w,1);
            else if(sub==1073741824ULL)pending++;
            else{
                put(w,sub!=0,1);
                while(pending){put(w,sub==0,1);pending--;}
            }
            low=2*(low-sub);high=2*(high-sub)+1;
            OPS(9,0,0);
        }
        if(enc&&w->p+pending+2>FRAME)return 0;
        prev=last;last=a;r=val[i]=(2*a+1)*33/(2*K);
        s=update(s,r,0);
        OPS(41,21,0);
    }
    if(enc){
        pending++;int v=low>=1073741824ULL;put(w,v,1);
        while(pending-- >0)put(w,1-v,1);
    }
    return !enc||w->p<=FRAME;
}
static void historical(int m,int p,int enc,Wire *wire,const double *x,byte *q,Bank *y,Bank *out){
    int val[FRAME],best=INT_MAX,len=INT_MAX;
    byte r[FRAME],winner[FRAME];
    if(m==PWL){
        int n=(FRAME+20)/(10+p),pos[100]={0,(FRAME-1)},v[100],scale=(1<<p)-1;
        if(enc){
            double err[100]={0};int peak[100]={0};
            for(int count=2,a=0;count<n;count++){
                for(int j=a;j<=a+(count>2);j++){
                    int l=pos[j],h=pos[j+1];err[j]=-1;
                    double slope=(x[h]-x[l])/(h-l);
                    for(int i=l+1;i<h;i++){
                        double e=fabs(x[i]-(x[l]+slope*(i-l)));
                        if(e>err[j])err[j]=e,peak[j]=i;
                    }
                    OPS(0,h-l+1,(h-l-1)*5+2);
                }
                a=0;for(int j=1;j<count-1;j++)if(err[j]>err[a])a=j;
                OPS(0,0,count-2);
                for(int j=count-1;j>a;j--)pos[j+1]=pos[j],peak[j]=peak[j-1],err[j]=err[j-1];
                pos[a+1]=peak[a];
            }
        }
        for(int i=1;i<n-1;i++)pos[i]=field(wire,enc,pos[i],10);
        pos[n-1]=(FRAME-1);
        for(int i=0;i<n;i++)v[i]=field(wire,enc,enc?lrint(fmin(scale,x[pos[i]]*scale/top)):0,p);
        for(int j=1;j<n;j++)for(int i=pos[j-1];i<=pos[j];i++){
            double u=v[j-1]+(double)(i-pos[j-1])*(v[j]-v[j-1])/(pos[j]-pos[j-1]);
            winner[i]=rankof(u*top/scale);
        }
        OPS(18*FRAME,7*FRAME,11*FRAME);
    }else if(m==RICE){
        if(!enc){
            int mode=get(wire,9),k=mode%5,b=mode/5%10,si=mode/50,prev=0;
            for(int i=0;i<ng[si];i++){
                int z=0;
                while(!get(wire,1)&&wire->p<=FRAME)z++;
                z=(z<<k)+get(wire,k);
                val[i]=prev+=(z&1)?-(z+1)/2:z/2;
            }
            expand(si,p,ng[si],val,delta[b],1,winner);
        }else for(int si=0;si<10;si++)for(int b=0;b<10;b++){
            int n=ng[si],z[FRAME],prev=0,tot[5]={0};
            if(n>(FRAME-9))continue;
            for(int i=0;i<n;i++){
                val[i]=lrint(x[grid[si][i]]/delta[b]);
                int d=val[i]-prev;prev=val[i];z[i]=d<0?-2*d-1:2*d;
                for(int j=0;j<5;j++)tot[j]+=(z[i]>>j)+1+j;
            }
            OPS(n*19,n*2,n*2);
            int k=0;for(int j=1;j<5;j++)if(tot[j]<tot[k])k=j;
            int size=tot[k]+9;
            if(size>FRAME)continue;
            expand(si,p,n,val,delta[b],1,r);
            int d=score(r,y);
            if(d<best||(d==best&&size<len)){
                best=d;len=size;memcpy(winner,r,FRAME);
                *wire=(Wire){0};put(wire,si*50+b*5+k,9);
                for(int i=0;i<n;i++){
                    wire->p+=z[i]>>k;put(wire,1,1);put(wire,z[i],k);
                }
            }
        }
    }else{
        int eq=m==EQUIVAC;
        if(!enc){
            int mode=get(wire,1)?1+get(wire,7):0,si=mode_s[mode];
            ac(eq,mode,0,wire,NULL,val);
            expand(si,p,ng[si],val,1,0,winner);
        }else for(int mode=0;mode<90;mode++){
            int si=mode_s[mode];Wire w={0};
            if(!ac(eq,mode,1,&w,q,val))continue;
            expand(si,p,ng[si],val,1,0,r);
            int d=score(r,y);
            if(d<best||(d==best&&w.p<len)){
                best=d;len=w.p;memcpy(winner,r,FRAME);*wire=w;
            }
            if(mode==0)break;
        }
    }
    if(enc&&m!=PWL&&best==INT_MAX)wire->p=1025;
    else play(winner,out);
}
int codec(int m,int p,int enc,double *x,byte *stream,Bank *out,long long *counts){
    memset(ops,0,sizeof(ops));
    for(int ep=0;ep<2048/FRAME;ep++,out+=FRAME,stream+=FRAME/8){
        Wire w={0};byte q[FRAME];Bank y[FRAME],s={0};
        int eq=m==EQSTATE||m==EQBLIND;
        if(!enc)memcpy(w.data,stream,FRAME/8);
        if(enc&&m>=SQ1&&m<=RLE){
            int n=(m==RANK5||m==FRONT)?FRAME/5:FRAME;
            OPS(n*15,n*5,n*5);
            if(m<=DPCM2||m==SNAP)OPS((16*FRAME),(16*FRAME),0);
        }else if(enc&&m>=EXACTAC&&m!=PWL){
            for(int i=0;i<FRAME;i++){
                q[i]=rankof(x[i]);
                if(m!=LOCAL&&m!=RANK5&&m!=FRONT&&m!=RLE)
                    y[i]=s=update(s,q[i],eq);
            }
            OPS(FRAME*15,FRAME*5,FRAME*5);
            if(m!=LOCAL&&m!=RANK5&&m!=FRONT&&m!=RLE)OPS((16*FRAME),(16*FRAME),0);
        }
        if(m<=EQBLIND){
            Bank src={0};
            s=(Bank){0};
            for(int i=0;i<FRAME;i+=8){
                if(enc&&m!=WAVE&&m!=PEAK){
                    for(int j=i;j<i+8;j++){
                        q[j]=rankof(x[j]);
                        if(m!=LOCAL)y[j]=src=update(src,q[j],eq);
                    }
                    OPS(120,40,40);if(m!=LOCAL)OPS(128,128,0);
                }
                int k=enc?choose(m,p,x+i,q+i,y+i,s):0;
                k=field(&w,enc,k,8);
                for(int j=0;j<8;j++)out[i+j]=s=update(s,vq[m==RVQ][k][j],eq);
            }
            OPS((16*FRAME),(17*FRAME),0);
        }else if(m<=RLE)online(m,p,enc,&w,q,y,out,x);
        else historical(m,p,enc,&w,x,q,y,out);
        if(enc){
            if(w.p>FRAME)return 1;
            memcpy(stream,w.data,FRAME/8);x+=FRAME;
        }else if(w.p>FRAME && m!=EXACTAC&&m!=EQUIVAC)return 2;
        OPS(FRAME*5,0,0);
    }
    memcpy(counts,ops,sizeof(ops));return 0;
}
"""
def build(frame):
    global lib,mem,ptr
    mem = os.memfd_create('r16_cpu')
    path = '/proc/self/fd/'+str(mem)
    subprocess.run(['gcc',f'-DFRAME={frame}','-pipe','-O3','-ffp-contract=off','-march=native','-shared','-fPIC',
                    '-x','c','-','-o',path,'-lm'],input=kernel.encode(),pass_fds=(mem,),check=True)
    lib = ct.CDLL(path)
    ptr = lambda x: ct.c_void_p(x.ctypes.data)
    lib.codec.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4
    for f in ('init','set_weights','bank_map','bind_model'):
        getattr(lib,f).restype = None
    return lib

def oracle(x,eq=False):
    q = ranks(x)
    if eq:
        mid = (lo+hi+(lo+hi>31))//2
        return np.packbits(q.reshape(-1,1)>mid,axis=1,bitorder='little')
    return np.frombuffer(b''.join(v.to_bytes(62,'little') for v in trace(q)),np.uint8).reshape(-1,62)

pop = np.array([i.bit_count() for i in range(256)],np.uint8)
frozen = {}
cdfs = []
def prepare(train,cal):
    assert np.array_equal(np.quantile(train,np.arange(1,33)/33),th)
    cb = fit(train,256)
    first = fit(train,16)
    z = train.reshape(-1,8)
    i = ((z*z).sum(1,keepdims=True)+(first*first).sum(1)-2*(z@first.T)).argmin(1)
    second = fit(z-first[i],16)
    additive = (first[:,None]+second).reshape(-1,8)
    books = ranks(np.stack([cb,additive]))
    top = np.quantile(train,.9995)
    for target_lib in libraries: target_lib.init(ptr(th),ptr(cb),ptr(books),ct.c_double(top))
    frozen.update(thresholds_sha256=sha(th.tobytes()),centroids_sha256=sha(cb.tobytes()),
                  additive_sha256=sha(additive.tobytes()),peak_top=top)
    tq,cq = ranks(train),ranks(cal)
    weights = []
    for h in (1,2,4):
        q = tq.reshape(-1,1024).astype(int)
        prev = np.pad(q,((0,0),(2*h,0)))
        last = prev[:,h:h+1024]
        trend = 1+np.sign(last-prev[:,:1024])
        # Transition model for a uniformly chosen position in the next hold.
        hist = np.ones((3,33,33),dtype=np.int32)
        for j in range(h):
            np.add.at(hist,(trend[:,:1024-j],last[:,:1024-j],q[:,j:]),1)
        weights.append(np.pad(hist.cumsum(-1),((0,0),(0,0),(1,0))))
    weights = np.array(weights,np.int32)
    for target_lib in libraries: target_lib.set_weights(ptr(weights))
    frozen['transition_sha256'] = sha(weights.tobytes())
    # Greedy k-center in TRAIN trace Hamming distance. Map every unobserved
    # relay to the nearest selected one. Frozen even on HAR.
    y = np.unpackbits(np.vstack([oracle(x) for x in train]),axis=1,bitorder='little').astype(np.float32)
    total = y.sum(0)
    d = total[:,None]+total[None,:]-2*(y.T@y)
    chosen = [int(d.sum(1).argmin())]
    for _ in range(31):
        best = d[chosen].min(0)
        best[chosen] = -1
        chosen.append(int(best.argmax()))
    for h in range(3):
        idx = np.array(chosen[:8<<h],np.int32)
        nearest = d[idx].argmin(0).astype(np.int32)
        nearest[idx] = np.arange(len(idx))
        for target_lib in libraries: target_lib.bank_map(h,ptr(idx),ptr(nearest))
    frozen['snapshot_relays'] = chosen
    for eq in (0,1):
        lengths = [sum(len(model.run(q)) for q in cq)
                   for model in (Direct(tq,0,o,eq) for o in (1,2,3))]
        order = int(np.argmin(lengths))+1
        frozen['AC'+str(eq)] = dict(cal_length=lengths,order=order)
        for m in range(90):
            model = Direct(tq,m,order,eq)
            cdfs.append(np.array(model.cdf,np.int32))
            for target_lib in libraries: target_lib.bind_model(eq,m,order,ptr(cdfs[-1]))

C = 'VQ-Stateful-ZeroSuffix'
T = 'VQ-ThresholdLocal'
scalar = ['SC-1bit-SQ','SC-2bit-Stride2-SQ','SC-4bit-Stride4-SQ','SC-Deadzone-SQ',
          'SC-ClosedLoop-DPCM','SC-2bit-DPCM']
snap = ['Snapshot-8','Snapshot-16','Snapshot-32']
direct = ['Rank5-ZOH',*snap,'Boundary5-ZOH','Direct-LossyRelay-RLE']
sub = 'Subsampled-Relay-2048b'
hist = ['Direct-ExactRank-AC','Direct-RelayEquiv-AC','DPCM-Rice','PWL-Peak']
ctrl = ['VQ-ZeroHysteresis','VQ-Memoryless-SameLoss']
names = [C,T,'VQ-Waveform','SC-JointRVQ','VQ-PeakAware',*ctrl,*scalar,
         direct[0],snap[0],direct[-2],direct[-1],*hist]
params = {name:(m,0) for m,name in enumerate(names)}
params.update({s:(14,i) for i,s in enumerate(snap)})
panel = [C,T,'VQ-Waveform','VQ-PeakAware','SC-JointRVQ',*scalar,*direct,sub,*hist]
delay = {k:(1023 if k in hist else 7 if k.startswith('VQ-') or k=='SC-JointRVQ'
            else 3 if k==scalar[2] else 1 if k in (scalar[1],scalar[3],scalar[5]) else 0)
         for k in panel+ctrl}
calls = dict(streams=0,wire_mismatches=0,trace_mismatches=0)
buf = [np.empty((2048,64),np.uint8) for _ in range(2)]
counts = np.empty((2,3),np.int64)
wire = np.empty(256,np.uint8)
def run(name,x,target):
    m,p = params[name]
    lib = libraries[int(x.shape[-1]==1024)]
    # Internal TX reconstruction and independent RX output use separate buffers.
    # No source, target or encoder scratch is passed to the decoder.
    args = (m,p,1,ptr(x),ptr(wire),ptr(buf[0]),ptr(counts[0]))
    t = time.thread_time_ns()
    err = lib.codec(*args)
    enc = time.thread_time_ns()-t
    assert not err,(name,p,err)
    payload = wire.tobytes()
    bitstring = np.unpackbits(wire,bitorder='big')
    rx = np.packbits(bitstring,bitorder='big')
    calls['wire_mismatches'] += int(rx.tobytes()!=payload or len(bitstring)!=2048)
    args = (m,p,0,None,ptr(rx),ptr(buf[1]),ptr(counts[1]))
    t = time.thread_time_ns()
    err = lib.codec(*args)
    dec = time.thread_time_ns()-t
    assert not err,(name,p,err)
    calls['streams'] += 1
    calls['trace_mismatches'] += int(not np.array_equal(buf[0],buf[1]))
    assert not calls['trace_mismatches'] and not calls['wire_mismatches'],(name,p)
    loss = int(pop[buf[1][:,:62]^target].sum())
    return loss,payload,enc/1e6,dec/1e6

def calibrate(cal,targets):
    grid_params = {'VQ-PeakAware':[1,4,16],**{k:[0,1] for k in hist[:3]},hist[3]:range(2,9),
                   scalar[4]:[100*j+k for j in (1,2,3) for k in (1,2,3,4,6,8)],
                   scalar[5]:[100*j+k for j in (1,2,3) for k in (1,2,3,4,5)],
                   direct[-1]:range(1,13)}
    scores = {}
    for k,values in grid_params.items():
        m = params[k][0]
        scores[k] = {}
        for p in values:
            params[k] = (m,p)
            scores[k][p] = sum(run(k,x,y)[0] for x,y in zip(cal,targets))
        params[k] = (m,min(scores[k],key=scores[k].get))
    scores[sub] = {k:sum(run(k,x,y)[0] for x,y in zip(cal,targets)) for k in direct[:-1]}
    winner = min(scores[sub],key=scores[sub].get)
    params[sub] = params[winner]
    frozen.update(cal_errors=scores,subsampled_choice=winner,params=params)
    print('CAL frozen',cpu(),winner,flush=True)

timing = []
rows = {}
def evaluate(dataset,ids,data,panel_order):
    result = []
    metrics = {k:[] for k in panel_order}
    for i,(sid,x) in enumerate(zip(ids,data)):
        if dataset.startswith('har_') and i==0:
            x = x.reshape(4,512)
        target = oracle(x)
        # Frozen cyclic interleaving, same rotations on each domain.
        a = i%len(panel_order)
        for k in panel_order[a:]+panel_order[:a]:
            loss,bits,enc,dec = run(k,x,target)
            metrics[k].append([enc,dec,*counts.flatten()])
            result.append(dict(subject=sid,method=k,relay_errors=loss,outputs=N,loss=loss/N,
                           transmitted_bits=8*len(bits),stream_sha256=sha(bits),
                           delay_samples=min(x.shape[-1]-1,delay[k]),reset_interval=x.shape[-1],encoder_ms=enc,decoder_ms=dec,
                           trace_mismatches=0))
    rows[dataset] = result
    if dataset!="cal": table("per_subject_"+dataset+".csv",result)
    for k,values in metrics.items():
        a = np.array(values)
        row = dict(dataset=dataset,method=k,subjects=len(a),delay_samples=delay[k])
        for j,side in enumerate(('encoder','decoder')):
            row.update({side+'_median_ms':np.median(a[:,j]),side+'_p95_ms':np.percentile(a[:,j],95),
                        side+'_total_ms':a[:,j].sum()})
            for b,kind in enumerate(('integer_ops','table_reads','fp_ops')):
                row[side+'_estimated_'+kind] = round(a[:,2+j*3+b].mean())
        row['process_peak_KiB_through_panel'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        timing.append(row)
    table("timing_benchmarks.csv",timing)
    print(dataset,cpu(),flush=True)
    return {k:np.array([r['relay_errors'] for r in result if r['method']==k]) for k in panel_order}

def p95(ds,k,side='encoder'):
    return next(r[side+'_p95_ms'] for r in timing if r['dataset']==ds and r['method']==k)

def check_prefix(cal):
    audit = {}
    for k in panel:
        if delay[k]==1023:
            continue
        x = cal[0]
        run(k,x,oracle(x))
        ref = buf[1].copy()
        changed = []
        for cutoff in (1,253,512,1017):
            v = x.copy()
            v[0,cutoff:] = 0
            run(k,v,oracle(v))
            ix = np.flatnonzero(np.any(ref!=buf[1],axis=1))
            first = int(ix[0]) if len(ix) else None
            assert first is None or first>=cutoff//(1+delay[k])*(1+delay[k]),(k,cutoff)
            assert np.array_equal(ref[1024:],buf[1][1024:])
            changed.append([cutoff,first])
        audit[k] = changed
    return audit
def load_har():
    # First disjoint groups of 8 on the even-offset grid of each verified
    # segment. A row is never treated as continuous on labels alone.
    allowed.update(HAR+f for f in HAR_FILES)
    hashes = {}
    def read(f):
        path = HAR+f
        raw = Path(path).read_bytes()
        hashes[f] = sha(raw)
        return np.fromstring(raw,sep=' ')
    subject,activity = (read(f).astype(int) for f in HAR_FILES[:2])
    ids = np.unique(subject)
    assert len(subject)==len(activity)==7352 and len(ids)==21
    assert np.array_equal(ids,[1,3,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26,27,28,29,30])
    signals = np.stack([read(f).reshape(-1,128) for f in HAR_FILES[2:]])
    assert signals.shape==(6,7352,128) and np.isfinite(signals).all()
    same = (subject[:-1]==subject[1:])&(activity[:-1]==activity[1:])
    overlap = np.all(signals[:,:-1,64:]==signals[:,1:,:64],axis=(0,2))
    breaks = np.r_[0,np.flatnonzero(~(same&overlap))+1,len(subject)]
    choices = []
    for sid in ids:
        groups = []
        for l,h in zip(breaks,breaks[1:]):
            if subject[l]!=sid:
                continue
            for j in range(l,h-14,16):
                if groups and j==groups[-1][-1]+1 and overlap[j-1]:
                    continue
                groups.append(list(range(j,j+16,2)))
        if len(groups)<2:
            # Public framing by stream position. First participant in each
            # HAR channel is four 512-bit packets, all remaining pairs are
            # 1024-bit packets. No ID, source label or side channel at RX.
            assert sid==ids[0]
            chunks = [list(range(l,l+8,2)) for l,h in zip(breaks,breaks[1:])
                      if subject[l]==sid and h-l>=7][:4]
            groups = [chunks[0]+chunks[1],chunks[2]+chunks[3]]
        else:
            assert sid!=ids[0]
        choices.append(groups[:2])
    ix = np.array(choices)
    assert len(np.unique(ix))==336
    info = dict(files=hashes,subject_ids=ids,rows_zero_based=ix,
                activities=activity[ix],adjacent_same_label_pairs=int(same.sum()),
                verified_64_sample_overlaps=int((same&overlap).sum()),
                internal_resets={"1":[512,1536]},frame_samples=1024)
    def magnitude(start):
        a = signals[start:start+3,ix].reshape(3,21,2,1024)
        norm = np.sqrt((a*a).sum(0))
        return np.ascontiguousarray(9.80665*norm+(9.80665 if start else 0.))
    return ids,magnitude(0),magnitude(3),info

def controls(xs):
    mismatch = dict(indices=0,relay_outputs=0,loss=0)
    total = [0,0]
    for x in xs:
        y = oracle(x,True)
        l,b,*_ = run(ctrl[0],x,y)
        saved = buf[1].copy()
        d,c,*_ = run(ctrl[1],x,y)
        total[0]+=l
        total[1]+=d
        mismatch['indices']+=sum(t!=u for t,u in zip(b,c))
        mismatch['relay_outputs']+=int(pop[saved^buf[1]].sum())
        mismatch['loss']+=int(l!=d)
    return dict(mismatches=mismatch,errors=total,indices=len(xs)*256,
                gain_pct=100*(1-total[0]/total[1]) if total[1] else None)

def boot(ds,loss,ceiling):
    n = len(loss[C])
    rng = np.random.default_rng(seed)
    draw = rng.integers(n,size=(B,n))
    all_k = [k for k in panel if k!=C]
    pools = dict(overall=all_k,scalar=scalar,direct=[*direct,sub],
                 zero_delay_scalar=[k for k in scalar if not delay[k]],
                 zero_delay=[k for k in all_k if not delay[k]],
                 within_ceiling=[k for k in all_k if p95(ds,k)<=ceiling],
                 same_delay=[k for k in all_k if delay[k]==7],
                 historical=[T,'VQ-Waveform','VQ-PeakAware',*hist],
                 subsampled=direct[:-1],dpcm=scalar[4:],sq=scalar[:4])
    samples = {k:v[draw].sum(1) for k,v in loss.items()}
    def effect(pool):
        if not pool:
            return None
        k = min(pool,key=lambda k:int(loss[k].sum()))
        b,c = loss[k],loss[C]
        best = np.minimum.reduce([samples[a] for a in pool])
        delta = (best-samples[C])/(n*N)
        gain = 100*(1-samples[C]/best) if best.min()>0 else None
        return dict(members=pool,best=k,delta=float((b-c).mean()/N),
                    delta_ci95=np.percentile(delta,[2.5,97.5]),
                    gain_pct=float(100*(1-c.sum()/b.sum())) if b.sum() else None,
                    gain_ci95=np.percentile(gain,[2.5,97.5]) if gain is not None else None,
                    wins=int((c<b).sum()),ties=int((c==b).sum()))
    return dict(errors={k:int(v.sum()) for k,v in loss.items()},
                loss_pct={k:float(100*v.mean()/N) for k,v in loss.items()},
                individual={k:effect([k]) for k in all_k},
                families={k:effect(v) for k,v in pools.items()})

def qualifies(a,percent,wins=0,pp=0):
    return bool(a and a['gain_pct'] is not None and a['gain_ci95'] is not None and
                a['gain_pct']>=percent and a['delta']*100>=pp and
                a['delta_ci95'][0]>0 and a['wins']>=wins)

def table(filename,values):
    with open(filename,'w') as f:
        writer = csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)

def dump(obj):
    return json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.tolist())+'\n'

def decide(stats,control,prefix,ceiling):
    w = stats['wisdm']
    g1 = {k:w['loss_pct'][k]-v for k,v in [(C,8.675),(T,11.344)]}
    g2 = dict(G2_strict_zero_sample_delay='FAIL',G2_block_causal_zero_future_block='PASS',
              review_rate_match=False,requested_rate_match=True,delay_samples=delay,
              CAL_suffix_cut_and_first_change=prefix,
              true_zero_delay_scalar_beats_challenger={s:
              v['families']['zero_delay_scalar']['delta']<0 for s,v in stats.items()})
    g4 = w['individual'][T]['gain_pct']
    control['restored_gain_pct'] = g4
    g5 = {s:qualifies(stats[s]['families']['overall'],3,14) for s in ('har_total','har_body')}
    g6 = {}
    g7 = {}
    for s,z in stats.items():
        a = z['families']['within_ceiling']
        g6[s] = dict(encoder_ms=p95(s,C),encoder_pass=p95(s,C)<=ceiling,
             decoder_ms=p95(s,C,'decoder'),decoder_limit_ms=2*p95(s,T,'decoder'),
             decoder_pass=p95(s,C,'decoder')<=2*p95(s,T,'decoder'),
             quality_pass=qualifies(a,5,14,.4) if s=='wisdm' else qualifies(a,3,14))
        g7[s] = {k:qualifies(z['families'][k],3) for k in ('scalar','direct')}
    passes = [
        not events and max(map(abs,g1.values()))<=.005 and N*18==18284544,
        not calls['trace_mismatches'] and not calls['wire_mismatches'] and
        g2['review_rate_match'] and delay[C]==0,
        qualifies(w['families']['overall'],5,14,.40),
        not any(control['mismatches'].values()) and control['gain_pct']==0 and g4>=15,
        all(g5.values()),
        all(v['encoder_pass'] and v['decoder_pass'] and v['quality_pass'] for v in g6.values()),
        all(all(v.values()) for v in g7.values()) and cpu()<=120]
    gates = {f'G{i}':'PASS' if p else 'KILL' for i,p in enumerate(passes,1)}
    return dict(verdict='PASS' if all(passes) else 'KILL',gates=gates,replication_diff_pp=g1,
                delay_audit=g2,control=control,HAR_pass=g5,deployment=g6,necessity=g7)

def report(s):
    stats = s['domains']
    w = stats['wisdm']
    g = s['gates']
    ctrl_result = s['control']
    diff = s['replication_diff_pp']
    def effect(a):
        if a is None:
            return 'none | — | — | —'
        l,h = 100*a['delta_ci95']
        u,v = a['gain_ci95']
        return (f"{a['best']} | {100*a['delta']:.4f} [{l:.4f}, {h:.4f}] | "
                f"{a['gain_pct']:.3f} [{u:.3f}, {v:.3f}] | {a['wins']}")
    lines = [f"""# R16-C1 · {s['verdict']}

The eight-sample encoder uses no future block. Its first output requires the last sample of the current block. That seven-sample delay alone kills the strict claim. All gates were evaluated.

| Gate | Verdict | Evidence |
|---|---|---|
| G1 Hygiene and replication | {g['G1']} | {s['firewall_events']} firewall events. WISDM 18 × 2,048 × 496 = 18,284,544 outputs. Local {w['loss_pct'][T]:.6f}% ({diff[T]:+.6f} pp), stateful {w['loss_pct'][C]:.6f}% ({diff[C]:+.6f} pp). Tolerance ±0.005 pp. |
| G2 Wire and causality | {g['G2']} | {calls['streams']} checked streams including calibration and controls. {calls['wire_mismatches']} wire and {calls['trace_mismatches']} trace mismatches. Strict delay FAIL, block causality PASS. The review's literal rate also differs. |
| G3 WISDM | {g['G3']} | Requires ≥5% gain, ≥0.40 pp, positive lower Δ bound and ≥14/18 wins against the strongest competitor. |
| G4 Mechanism | {g['G4']} | {ctrl_result['indices']} index comparisons, {sum(ctrl_result['mismatches'].values())} discrepancies across indices, relay outputs and subject losses. Both errors {ctrl_result['errors']}, gain {ctrl_result['gain_pct']:.6f}%. Hysteresis restored {ctrl_result['restored_gain_pct']:.4f}% vs local (≥15% required). |
| G5 HAR | {g['G5']} | Each channel needs ≥3%, positive lower Δ bound and ≥14/21 wins. Total {s['HAR_pass']['har_total']}, body {s['HAR_pass']['har_body']}. |
| G6 Deployment | {g['G6']} | Frozen encoder ceiling {s['ceiling_ms']:.6f} ms. Decoder ceiling 2× local by domain. G3/G5 required within ceiling. See timing table. |
| G7 Necessity | {g['G7']} | ≥3% with positive lower Δ bound against scalar/DPCM and causal direct separately on all three evaluations, within 120 CPU-s. |

## Paired comparisons

Δ is baseline minus challenger in percentage points. Gain is 100 × (1 − challenger mean / baseline mean). Brackets are paired 95% percentile intervals over {B:,} complete-subject resamples, NumPy seed {seed}. Each replicate uses its own best aggregate baseline in each family. Wins use the observed aggregate winner and exclude ties. The overall pool includes even the longer-delay historical codecs. The zero-delay, matched-delay and latency-limited pools isolate those comparisons.

| Domain | Pool | Best baseline | Δ pp [95%] | Gain % [95%] | Wins |
|---|---|---|---:|---:|---:|"""]
    for ds,d in stats.items():
        for family,a in d['families'].items():
            lines.append(f'| {ds} | {family} | {effect(a)} |')
    lines.append("""
## Execution disagreement

All values are percentages. Each WISDM subject and each HAR participant contributes 1,015,808 outputs per evaluation. The delay is the maximum number of subsequent samples needed before release.

| Method | Delay | WISDM | HAR total | HAR body |
|---|---:|---:|---:|---:|""")
    for k in panel:
        lines.append(f'| {k} | {delay[k]} | '+ ' | '.join(f"{d['loss_pct'][k]:.5f}" for d in stats.values())+' |')
    lines.append(f"""
## Deployment

One CPU thread pinned to logical CPU {core}, batch one, native CPU kernel, FP64 waveform arithmetic, integer relay scoring. Ten CAL warm-ups per method preceded a cyclic interleaved pass per dataset. Each timed call processes one 2,048-sample subject. Encoder time includes source rank conversion when needed, state tracking, search and packing. Decoder time includes unpacking and reconstruction. Scoring and transport checks are outside the timers. The fastest replay CAL state-aware classical method was {s['fastest']}. The frozen ceiling is twice the original fastest p95 (0.0367428 ms). CAL replay would give {s['cal_replay_ceiling_ms']:.6f} ms. No rescaling for speed or release delay.

| Domain | Encoder p95 ms | Ceiling ms | Decoder p95 ms | Decoder limit ms | In-budget quality pass |
|---|---:|---:|---:|---:|---|""")
    for ds,a in s['deployment'].items():
        lines.append(f"| {ds} | {a['encoder_ms']:.6f} | {s['ceiling_ms']:.6f} | {a['decoder_ms']:.6f} | {a['decoder_limit_ms']:.6f} | {a['quality_pass']} |")
    lines.append("""
| Method | CAL enc/dec p95 ms | WISDM | HAR total | HAR body |
|---|---:|---:|---:|---:|""")
    for k in panel:
        lines.append(f'| {k} | '+' | '.join(f"{p95(ds,k):.4f}/{p95(ds,k,'decoder'):.4f}" for ds in ['cal',*stats])+' |')
    lines.append(f"""
The timing CSV gives medians, p95s, totals, cumulative process peak RSS and estimated algorithmic operations per subject. Integer, lookup and floating counts are kernel estimates, excluding loop and copy overhead. RSS is a shared high-water mark, not isolated codec allocation. Individual paired comparisons follow below.

## Protocol and limitations

- The requested R14 rate is 1,024 bits per 1,024-sample episode, exactly 2,048 bits per subject. R16-REV G2 literally requires 2,048 per 1,024. This experiment follows the explicit task and cannot establish a 2-bit/sample result. No variable-length timing channel is used. Frames have a fixed public schedule. Any unused tail bits are zero. The receiver gets only the packed stream and frozen tables. Prefix perturbations on CAL are recorded in the summary.
- WISDM uses the first qualifying A and B runs with resets, SHA-checked manifest, 22/24 eligible TRAIN, 9 CAL and 18 DEV. The R14 32 thresholds match TRAIN quantiles exactly. Float64 Lloyd uses seed 14003 + K, 35 iterations maximum and first-index ties. RVQ jointly searches all 16 × 16 additive pairs. The control rounds pair midpoints toward the nearer extreme at half ranks, sets both thresholds equal, and compares explicit state updates with direct comparator lookup.
- VQ and RVQ release all eight reconstructions on the eighth sample (350 ms initial delay at 20 Hz, 140 ms at 50 Hz). The scalar coders release on the final sample of strides 1, 2 or 4. They solve weighted absolute-distance partitions over the current nested relay outcomes using TRAIN transition counts by decoded rank and trend. Deadzone forces the partition containing the previous rank to reconstruct it. DPCM uses sign persistence, clipped steps, and CAL-selected base and increment. Strided candidates are held constant and selected by exact block Hamming loss.
- Direct snapshots emit 8, 16 or 32 selected relay bits at stride 8, 16 or 32 and immediately hold nearest-neighbor reconstructions. TRAIN trace distances determine the banks. A full 496-bit bank at stride 8 would cost 63,488 bits per episode. Rank5 saturates rank 32 to 31 because 33 raw ranks cannot fit in five bits. Boundary5 instead merges the unique equivalent pair given the receiver state. Both send 204 fields with four padding bits. CAL selected {frozen['subsampled_choice']} for {sub}. RLE uses unary no-event gaps, a one-bit event flag and five-bit boundary value under a 32-bit window cap, holding when fewer than six bits remain. The event threshold was chosen on CAL.
- The two historical AC families, Rice and PWL retain offline search with independent episode framing to meet the per-episode cap. Their headers, knot positions and termination are charged. These are delayed comparators. Historical VQ-PeakAware uses a CAL-selected peak weight. All baseline results remain in the overall comparison.
- HAR uses only the eight authorized train files. The first two disjoint groups of eight even-offset windows within verified contiguous subject/activity segments were selected in file order. Consecutive source rows must share all 64 overlapping samples across six channels. Participant 1 lacked a full run. Its first four qualifying four-window segments form two frames, with a reset at sample 512 of each. Both ends use the same fixed packet schedule per HAR channel (first four packets of 512 bits, then 40 of 1,024). No individual labels travel to RX. All methods use the same boundaries. This schedule assumes a stream starting at its known origin. Total uses 9.80665 × norm and body uses 9.80665 × norm + 9.80665 m/s². No HAR-derived normalization, calibration or model choice. Row indices and hashes are in the summary.
- CPU {s['cpu_seconds']:.3f} s including compiler children, wall {s['wall_seconds']:.3f} s, GPU 0.00 min. Peak RSS {s['peak_KiB']} KiB. Timings vary by machine. The first run stopped on HAR continuity before scoring HAR and before writing the WISDM rows. CAL and WISDM timing therefore ran twice, a deviation from the single-pass plan. The original model, policies and ceiling were verified by matching the first freeze digest. No results were used to alter any codec. Including conservative allowances for the interruption, synthetic checks and continuity inspection gives ≤{s['cpu_seconds_upper_bound']:.3f} CPU-s and ≤{s['wall_seconds_upper_bound']:.3f} active run seconds.

## All individual paired tests

| Domain | Baseline | Δ pp [95%] | Gain % [95%] | Wins |
|---|---|---:|---:|---:|""")
    for ds,d in stats.items():
        for a in d['individual'].values():
            lines.append(f'| {ds} | {effect(a)} |')
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
    stage = {}
    global libraries
    libraries = [build(512),build(1024)]
    ti,train = wisdm('TRAIN',1600,1624,22)
    ci,cal = wisdm('CAL',1624,1633,9)
    stage['startup_and_source'] = cpu()
    prepare(train,cal)
    targets = [oracle(x) for x in cal]
    calibrate(cal,targets)
    for i in range(10):
        for k in panel:
            run(k,cal[i%9],targets[i%9])
    evaluate('cal',ci,cal,panel)
    eligible = scalar + [direct[-2],direct[-1]]
    fastest = min(eligible,key=lambda k:p95('cal',k))
    # Preserve the first calibration ceiling across the interrupted run.
    replay_ceiling = 2*p95('cal',fastest)
    ceiling = 0.07348559999999998
    first = dict(frozen,ceiling_ms=ceiling,qualifying_classical=eligible,
                 HAR_total='norm * 9.80665',HAR_body='norm * 9.80665 + 9.80665',
                 python=sys.version,numpy=np.__version__,machine=os.uname().machine,
                 cpu_affinity=core,batch_size=1,threads=1,
                 source_sha256='a5d8827d828972ee0e8fa95a49d8fe6ec096916e3a4e65d455dcf1d485d9079f')
    first_digest = '664a19741ba077729c5aa797901c7a110f96b6d323221ce00a01dca99040d840'
    # Recreate the original insertion order for the freeze receipt.
    original = dict(frozen)
    for key in ('HAR_total','HAR_body','ceiling_ms','qualifying_classical','python','numpy','machine',
                'cpu_affinity','batch_size','threads','source_sha256'):
        original[key] = first[key]
    assert sha(dump(original).encode()) == first_digest
    frozen.update(HAR_total='norm * 9.80665',HAR_body='norm * 9.80665 + 9.80665',
                  ceiling_ms=ceiling,qualifying_classical=eligible,python=sys.version,numpy=np.__version__,
                  machine=os.uname().machine,cpu_affinity=core,batch_size=1,threads=1,
                  source_sha256=sha(Path(__file__).read_bytes()))
    digest = sha(dump(frozen).encode())
    print('freeze',digest,ceiling,flush=True)
    stage['calibration'] = cpu()-sum(stage.values())
    prefix = check_prefix(cal)
    wi,wis = wisdm('PROSPECTIVE_DEV',1633,1651,18)
    stage['replication_and_causality'] = cpu()-sum(stage.values())
    loss = dict(wisdm=evaluate('wisdm',wi,wis,panel))
    stage['wisdm'] = cpu()-sum(stage.values())
    ids,total,body,meta = load_har()
    for ds,x in [('har_total',total),('har_body',body)]:
        loss[ds] = evaluate(ds,ids,x,panel)
    stage['HAR'] = cpu()-sum(stage.values())
    assert digest==sha(dump(frozen).encode())
    control = controls(wis)
    stats = {k:boot(k,v,ceiling) for k,v in loss.items()}
    s = decide(stats,control,prefix,ceiling)
    for ds in stats:
        table('per_subject_'+ds+'.csv',rows[ds])
    table('timing_benchmarks.csv',timing)
    s.update(first_freeze_sha256=first_digest,cal_replay_ceiling_ms=replay_ceiling,
        prior_cpu_conservative_allowance_s=23,prior_wall_conservative_allowance_s=48,
        interruption='First pass stopped on HAR continuity before HAR scoring. WISDM and CAL timings replayed. Original freeze verified.',
        firewall_events=len(events),wire=calls,transmitted_bits_per_subject=2048,
        samples_per_episode=1024,bits_per_episode=1024,wisdm_outputs=N*18,HAR_outputs_each=N*21,
        domains=stats,bootstrap=dict(seed=seed,replicates=B,CI='paired subject percentile 2.5/97.5'),
        ceiling_ms=ceiling,fastest=fastest,freeze_sha256=digest,freeze=frozen,
        wisdm_manifest_sha256=sha(Path(MAN).read_bytes()),reference_sha256=sha(ref.encode()),
        wisdm_eligibility=audit,har=meta,gpu_minutes=0.0,cpu_by_stage=stage,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for _ in range(2):
        stage['control_inference_reporting'] = cpu()-sum(v for k,v in stage.items() if k!='control_inference_reporting')
        s.update(cpu_seconds=cpu(),wall_seconds=time.monotonic()-wall0)
        s.update(cpu_seconds_upper_bound=s['cpu_seconds']+23,wall_seconds_upper_bound=s['wall_seconds']+48)
        report(s)
        Path('summary.json').write_text(dump(s))
    print(s['verdict'],s['gates'],stage,cpu(),flush=True)

if __name__=='__main__':
    main()
