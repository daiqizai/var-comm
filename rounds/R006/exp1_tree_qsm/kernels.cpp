// Systematic Cauchy RS over GF(2^8), polynomial x^8+x^4+x^3+x^2+1.
// Data y, parity x: C[x,y] = 1/(x+y). All coordinates distinct.
#include <tmmintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;
using U=uint8_t;
static U mul[256][256], invs[256];
static __m128i lo[256],hi[256];
extern "C" void init(){
 for(int a=0;a<256;a++)for(int b=0;b<256;b++){
    int r=0;
    for(int x=a,y=b;y;y>>=1,x=x*2^((x&128)?285:0)) if(y&1)r^=x;
    mul[a][b]=r;
    if(r==1)invs[a]=b;
 }
 for(int a=0;a<256;a++){
    lo[a]=_mm_loadu_si128((__m128i*)mul[a]);
    U z[16]; for(int i=0;i<16;i++)z[i]=mul[a][16*i];
    hi[a]=_mm_loadu_si128((__m128i*)z);
 }
}
static inline void add(U *out,const U *in,U a){
 auto mask=_mm_set1_epi8(15);
 for(int j=0;j<512;j+=16){
    auto x=_mm_loadu_si128((const __m128i*)(in+j));
    auto r=_mm_xor_si128(_mm_shuffle_epi8(lo[a],x&mask),
                          _mm_shuffle_epi8(hi[a],_mm_srli_epi16(x,4)&mask));
    _mm_storeu_si128((__m128i*)(out+j),r^_mm_loadu_si128((__m128i*)(out+j)));
 }
}
extern "C" void encode(int n,int k,U *frames){
 for(int i=k;i<n;i++)for(int j=0;j<k;j++)add(frames+i*512,frames+j*512,invs[i^j]);
}
static U prod(int i,const int *set,int r){
 U v=1;
 for(int a=0;a<r;a++)if(set[a]!=i)v=mul[v][i^set[a]];
 return v;
}
// Interpolate f(x) = sum_j D_j/(x+j) after clearing the missing poles.
// Only live inputs are used. The caller's originals are read solely for verification.
extern "C" int recover(int n,int k,int trials,const U *frames,const U *live,U *ok){
 int M[256],P[256],J[256]; U coef[256],out[512];
 int tested=0;
 for(int t=0;t<trials;t++,live+=n,ok+=k){
    int r=0,s=0,h=0;
    for(int i=0;i<k;i++){
       ok[i]=live[i];
       if(live[i])J[h++]=i;else M[r++]=i;
    }
    for(int i=k;i<n && s<r;i++)if(live[i])P[s++]=J[h++]=i;
    if(s<r || !r)continue;
    for(int a=0;a<k;a++){
       int j=J[a]; coef[a]=mul[prod(j,M,r)][invs[prod(j,P,r)]];
    }
    for(int b=0;b<r;b++){
       int i=M[b]; U v=mul[prod(i,P,r)][invs[prod(i,M,r)]];
       memset(out,0,512);
       for(int a=0;a<k;a++)add(out,frames+J[a]*512,mul[v][mul[coef[a]][invs[i^J[a]]]]);
       if(memcmp(out,frames+512*i,512))return -1;
       ok[i]=1; tested++;
    }
 }
 return tested;
}
// Connected external-memory partition DP. dp[v,s] excludes the block of v.
// Cutting an edge costs its leaf flow (mean) or one extra access (worst).
extern "C" void partition(int m,int B,int worst,int *parent,int *flow,int *label){
 const int inf=100000000;
 vector<vector<int>> child(m),dp(m,vector<int>(B+1,inf)),take(m,vector<int>(B+1));
 vector<int> best(m),size(m);
 for(int i=0;i<m;i++)if(parent[i]>=0)child[parent[i]].push_back(i);
 for(int v=m-1;v>=0;v--){
    dp[v][1]=0;size[v]=1;
    for(int w:child[v]){
       vector<int> f(B+1,inf);
       for(int a=1;a<=size[v];a++)for(int b=0;b<=min(size[w],B-a);b++){
          int c=b?dp[w][b]:dp[w][best[w]]+(worst?1:flow[w]);
          int val=worst?max(dp[v][a],c):dp[v][a]+c;
          if(val<=f[a+b]){f[a+b]=val;take[w][a+b]=b;}
       }
       dp[v].swap(f);size[v]=min(B,size[v]+size[w]);
    }
    best[v]=1;
    for(int a=2;a<=size[v];a++)if(dp[v][a]<=dp[v][best[v]])best[v]=a;
 }
 for(int v=0;v<m;v++){
    if(parent[v]<0){label[v]=v;size[v]=best[v];}
    int a=size[v];
    for(auto it=child[v].rbegin();it!=child[v].rend();it++){
       int w=*it,b=take[w][a];a-=b;
       label[w]=b?label[v]:w;size[w]=b?b:best[w];
    }
 }
}
typedef int (*Check)(int,int,int,int);
// Flattened log survival lookup with per-block offsets. A swap changes two
// packet incidences and at most two RS factors for each affected leaf.
extern "C" int optimize(int m,int Q,int K,int G,int *left,int *right,int *pkt,
 int *block,int *offset,double *logs,int low,int steps,int seed,Check check){
 vector<int> a(K*Q),b(G*Q);
 vector<double> score(Q);
 for(int v=0;v<m;v++)for(int q=left[v];q<right[v];q++)a[pkt[v]*Q+q]++;
 for(int j=0;j<K;j++)for(int q=0;q<Q;q++)b[block[j]*Q+q]+=a[j*Q+q]>0;
 for(int g=0;g<G;g++)for(int q=0;q<Q;q++)score[q]+=logs[offset[g]+b[g*Q+q]];
 mt19937 gen(seed);int acc=0;
 vector<int> pool;
 for(int v=0;v<m;v++)if(pkt[v]>=low)pool.push_back(v);
 if(pool.empty())return 0;
 for(int step=0;step<steps;step++){
    int u=pool[gen()%pool.size()],v=pool[gen()%pool.size()];
    // Include local moves within contiguous heavy chains.
    if(step%2 && u+1<m){
       int w=min(m-1,u+1+int(gen()%35)); if(pkt[w]>=low)v=w;
    }
    int i=pkt[u],j=pkt[v],x=block[i],y=block[j];
    if(i==j)continue;
    auto change=[&](bool apply){
       double gain=0;
       for(int side=0;side<2;side++){
          int z=side?v:u,w=side?u:v;
          for(int q=left[z];q<right[z];q++){
             if(left[w]<=q && q<right[w])continue;
             int &ai=a[i*Q+q],&aj=a[j*Q+q],&bx=b[x*Q+q],&by=b[y*Q+q];
             int di=side?(ai==0):-(ai==1),dj=side?-(aj==1):(aj==0);
             int ox=offset[x]+bx,oy=offset[y]+by;
             double d=x==y?logs[ox+di+dj]-logs[ox]:
                     (logs[ox+di]-logs[ox])+(logs[oy+dj]-logs[oy]);
             if(apply){
                ai+=side?1:-1;aj+=side?-1:1;bx+=di;by+=dj;score[q]+=d;
             }else gain+=exp(score[q])*expm1(d);
          }
       }
       return gain;
    };
    if(change(false)>1e-30 && (!check || check(u,v,i,j))){
       change(true);swap(pkt[u],pkt[v]);acc++;
    }
 }
 return acc;
}
// Incidences are unique and sorted within each path. Sum losses rather
// than successes to retain resolution at low block failure probabilities.
extern "C" double cost(int Q,int K,int count,int *pairs,int *block,int *offset,double *logs){
 double loss=0;
 int a=0;
 for(int q=0;q<Q;q++){
    double score=0;
    while(a<count && pairs[a]/K==q){
       int g=block[pairs[a]%K],start=a++;
       while(a<count && pairs[a]/K==q && block[pairs[a]%K]==g)a++;
       score+=logs[offset[g]+a-start];
    }
    loss-=expm1(score);
 }
 return loss/Q;
}
