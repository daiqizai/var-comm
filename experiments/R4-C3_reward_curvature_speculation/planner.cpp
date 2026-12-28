// Compiled finite policy class. Units are ns. Only the replay driver holds the environment.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <chrono>
using namespace std;
using Depth=array<int,4>;
constexpr int M=5, L=32, U=80;
struct Trace{
    double setup,forecast,tail,repair,cost[L][4];
};
struct Model{
    double arrival[4],med[4],prior[4],price,setup,overhead;
    Trace sample[M]; // ordered, intact LOSO service scenarios
    double curve[4][U];
    double source[U],steps[U],edit[U]; // available cached prefix, required follow-up, re-noise
    double count,N,repair_value[9][9];
};
struct State {
    double time=0, speed=1;
    int pos=0;
    Depth d{};
    void complete(int mask,double dt,const Model& m){
        int b=__builtin_popcount(mask);
        for(int i=0;i<4;i++) d[i]+=(mask>>i)&1;
        speed=0.65*speed+0.35*clamp(dt/m.med[b-1],.65,1.75);
        time+=dt;
        pos++;
    }
};
struct Choice {int mask; double value;};
int available(const Model& m,double t){
    for(int i=0;i<4;i++) if(m.arrival[i]>t) return i;
    return 4;
}
int other(const Depth& d,int a){
    int n=0;
    for(int i=0;i<4;i++) if(i!=a) n=max(n,d[i]);
    return n;
}
// Receding rollout: every legal subset and waiting. Evaluate persistence of the
// subset to each arrival, with option to park before crossing an arrival.
// After a completion discard the rollout and solve again.
Choice plan(const Model& m,const State& s,double D,double early,int policy){
    int first=available(m,s.time);
    if(first==4) return {0,0};
    double weights[4]={early,early,1-early,1-early},survival=0;
    for(int i=first;i<4;i++) survival+=weights[i];
    double adj=1+(s.speed-1)*(policy==2?.95:.5);
    Choice best{0,-1};
    for(int mask=0;mask<16;mask++){
        int b=__builtin_popcount(mask);
        int cap=8;
        for(int a=0;a<4;a++)if(mask>>a&1) cap=min(cap,int(m.N)-s.d[a]);
        if(!cap)continue;
        // The arithmetic register writer advances one common PC per CUDA batch.
        if(m.N==8 && m.count==9 && b>1){
            int k=s.d[__builtin_ctz(mask)];
            bool legal=true;
            for(int a=0;a<4;a++) if((mask>>a&1) && s.d[a]!=k) legal=false;
            if(!legal) continue;
        }
        
        double value=0;
        for(int r=0;r<M;r++){
            const Trace& path=m.sample[r];
            double t=s.time;
            int n=0;
            for(int h=first;h<4;h++){
                double T=m.arrival[h];
                if(!mask) t=T;
                while(t<T && n<cap && mask){
                    double next=t+path.cost[(s.pos+n)%L][b-1]*adj+m.overhead;
                    if(n && next>T && next-T>m.med[0]*(policy==3?1.35:.72)) break;
                    t=next;n++;
                }
                double budget=D-max(t,T)-path.tail;
                if(budget<0)continue;
                int extra=0;
                while(extra<m.N){
                    budget-=adj*path.cost[(s.pos+n+extra)%L][0]+m.overhead;
                    if(budget<0) break;
                    extra++;
                }
                double u=0;
                for(int a=0;a<4;a++){
                    int depth=s.d[a]+((mask>>a&1)?n:0);
                    int k=min(int(m.N),depth+extra);
                    double v=m.curve[a][k];
                    if(m.count>9){
                        int source=0;
                        for(int j=0;j<4;j++) if(j!=a)
                            source=max(source,s.d[j]+((mask>>j&1)?n:0));
                        v=max(v,m.repair_value[source][extra]);
                    }
                    if(policy==4 || policy==3){
                        // envelope over legally retained previews
                        for(int j=0;j<k;j++) v=max(v,m.curve[a][j]);
                    }
                    u+=m.prior[a]*v;
                }
                value+=weights[h]*u;
            }
        }
        value/=M*survival;
        if(value>best.value+1e-12) best={mask,value};
    }
    return best;
}
// Post-packet optimization over all retained previews, true continuation,
// switching and re-noising from any compatible retained source.
int endpoint(const Model& m,State s,int a,double D,int policy){
    int maxsrc=other(s.d,a),current=s.d[a];
    double score=-1;
    int id=0;
    double costs[M][9];
    for(int r=0;r<M;r++){
        auto& p=m.sample[r];
        costs[r][0]=s.time+p.tail;
        for(int k=1;k<=8;k++) costs[r][k]=costs[r][k-1]+
            p.cost[(s.pos+k-1)%L][0]*(1+(s.speed-1)*(policy==2?.95:.5))+m.overhead;
    }
    for(int i=0;i<m.count;i++){
        if(m.source[i]>maxsrc)continue;
        int k=i<=m.N?max(0,i-current):int(m.steps[i]);
        int ok=0;
        for(int r=0;r<M;r++)
            ok+=costs[r][k]+m.edit[i]*m.sample[r].repair<=D;
        if(policy==4 && k && ok<M-1) continue;
        double v=m.curve[a][i]*ok;
        if(v>score+1e-12){score=v;id=i;}
    }
    return id;
}
double posterior(double p,double q,bool early){
    double x=early?q:1-q;
    return p*x/(p*x+(1-p)*(1-x));
}
extern "C" double benchmark(const Model* ptr,double D){
    auto t=chrono::steady_clock::now();
    volatile int x=0;
    for(int i=0;i<512;i++){
        State s;
        s.time=i*D/1024;
        x+=plan(*ptr,s,D,.5,i%5).mask;
        x+=endpoint(*ptr,s,i%4,D,i%5);
    }
    return chrono::duration<double,nano>(chrono::steady_clock::now()-t).count()/512;
}
// One paired draw, integrate over all four true packet actions.
extern "C" void replay(const Model* ptr,const Trace* live,double D,double p,double q,
    int regime_index,int signal,int purchase,int policy,int adaptive,double* out){
    const Model& m=*ptr;
    const Trace& path=*live;
    State s;
    bool use=adaptive && purchase;
    s.time=path.setup+(use?path.forecast:0);
    double early=use?posterior(p,q,signal):p;
    double T=m.arrival[regime_index];
    int calls=0;
    while(s.time<T && s.time<D && calls<40){
        int mask=plan(m,s,D,early,policy).mask;
        out[57+calls]=s.time;
        out[16+calls++]=mask;
        if(mask==0){
            s.time=max(s.time+m.overhead,m.arrival[available(m,s.time)]);
        }else{
            int b=__builtin_popcount(mask);
            s.complete(mask,path.cost[s.pos%L][b-1]+m.overhead,m);
        }
    }
    for(int a=0;a<4;a++){
        State z=s;
        int id=0,follow=0;
        bool decided=false;
        while(z.time<D && z.time>=T && z.pos<L){
            id=endpoint(m,z,a,D,policy);
            z.time+=m.overhead;
            decided=true;
            if(id<=m.N && id<=z.d[a]) break;
            if(id>m.N){
                z.time+=m.edit[id]*path.repair;
                for(int j=0;j<m.steps[id];j++){
                    z.time+=path.cost[z.pos++%L][0]+m.overhead;
                    follow++;
                }
                break;
            }
            z.complete(1<<a,path.cost[z.pos%L][0]+m.overhead,m);
            follow++;
            if(z.d[a]==m.N) {id=int(m.N);break;}
        }
        z.time+=path.tail;
        out[a]=id;
        out[4+a]=!decided || z.time>D;
        out[8+a]=z.time;
        out[12+a]=follow;
    }
    out[56]=calls;
}
// The blind scheduler is a table-driven policy portfolio, trained offline.
// Integrate over the exact regime/time/branch law and held-in service paths.
// Buying is optional and decided before seeing a signal. The price includes
// the empirical acquisition time even when the signal fails to change policy.
extern "C" int optimize(const Model* ptr,double D,double p,double q,double* out){
    const Model& m=*ptr;
    double total=0,base=0;
    for(int mode=0;mode<3;mode++){
        int signal=mode==1;
        double best=-1;
        int winner=0;
        for(int rule:{0,2,3,4}){
            double ev=0;
            for(int r=0;r<M;r++){
                for(int ti=0;ti<4;ti++){
                    double z[100]={};
                    replay(ptr,&m.sample[r],D,p,q,ti,signal,1,rule,mode!=0,z);
                    double weight=(ti<2?p:1-p)/(2*M);
                    if(mode) weight*=((ti<2)==signal?q:1-q);
                    for(int a=0;a<4;a++)
                        if(!z[a+4]) ev+=weight*m.prior[a]*m.curve[a][int(z[a])];
                }
            }
            if(ev>best+1e-12){winner=rule;best=ev;}
        }
        out[mode]=winner;
        out[mode+3]=best;
        if(mode)total+=best;
        else base=best;
    }
    return total>base+1e-12;
}
