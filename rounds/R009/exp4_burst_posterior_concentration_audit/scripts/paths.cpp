// Expanded-duration HSMM. State zero is dry, state j is the j-th wet hour.
// For dry hours the observation law depends on whether the next state is wet.
// Each edge array has two slots, ending in dry or continuing to age j+1.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
constexpr int T=336;
extern "C" void paths(int n, int k, const double* prob, const double* emit,
                     double* marg, double* first, unsigned char* paths_out, double* scores) {
    const int N=T*n;
    vector<double> fw(N), bw(N), w(2*N), z(T), logw(2*N);
    vector<double> best(N*k,-INFINITY);
    vector<unsigned char> choice(N*k);
    auto edge = [&](int t,int j,int h){return 2*(t*n+j)+h;};
    for(int t=0;t<T;++t) for(int j=0;j<n;++j) for(int h=0;h<2;++h){
        int e=edge(t,j,h);
        w[e]=(t==T-1 ? double(!h) : prob[2*j+h])*emit[t*3+(j?2:h)];
        logw[e]=w[e]>0?log(w[e]):-INFINITY;
    }
    fw[0]=prob[0]; fw[1]=prob[1];
    for(int t=0;t<T;++t){
        for(int j=0;j<n;++j) for(int h=0;h<2;++h){
            int e=edge(t,j,h);
            if(!w[e]) continue;
            double a=fw[t*n+j]*w[e];
            z[t]+=a;
            if(t<T-1) fw[(t+1)*n+(h?j+1:0)]+=a;
        }
        if(z[t]<=0){ scores[0]=NAN; return; }
        if(t<T-1) for(int j=0;j<n;++j) fw[(t+1)*n+j]/=z[t];
    }
    for(int t=T-1;t>=0;--t) for(int j=0;j<n;++j){
        int i=t*n+j;
        for(int h=0;h<2;++h){
            int e=edge(t,j,h);
            if(!w[e]) continue;
            double a=w[e]*(t==T-1?1:bw[(t+1)*n+(h?j+1:0)])/z[t];
            bw[i]+=a;
            marg[t*3+(j?2:h)]+=a*fw[i];
        }
        if(t==T-1) {best[i*k]=logw[2*i]; continue;}
        int a=(i+n-j)*k,b=(i+n+1)*k;
        int r=0,s=0;
        for(int l=0;l<k;++l){
            double u=logw[2*i]+best[a+r];
            double v=j+1<n?logw[2*i+1]+best[b+s]:-INFINITY;
            if(max(u,v)==-INFINITY) break;
            best[i*k+l]=max(u,v);
            choice[i*k+l]=(v>u)?(128+s++):r++;
        }
    }
    // Partition each missing run by its first wet hour (including carry-in).
    double dry=0;
    for(int t=0;t<T;++t){
        if(emit[3*t]!=1 || emit[3*t+2]!=1) continue;
        if(!t || emit[3*t-3]!=1 || emit[3*t-1]!=1){
            first[t]=marg[3*t+2];
            dry=fw[t*n];
        } else {
            first[t]=dry*w[edge(t-1,0,1)]*bw[t*n+1]/z[t-1];
            dry*=w[edge(t-1,0,0)]/z[t-1];
        }
    }
    int r=0,s=0;
    for(int l=0;l<k;++l){
        double a=log(prob[0])+best[r],b=log(prob[1])+best[k+s];
        if(max(a,b)==-INFINITY) break;
        scores[l]=max(a,b);
        int j=b>a, rank=j?s++:r++;
        for(int t=0;t<T;++t){
            paths_out[l*T+t]=j;
            int c=choice[(t*n+j)*k+rank];
            j=c>=128?j+1:0;
            rank=c%128;
        }
    }
}
