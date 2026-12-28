// Vertex-ordered Kruskal: activating a vertex exposes exactly its back edges,
// all at the current height. No wrapping. Single-threaded scratch storage.
#include <stdint.h>
#include <string.h>
#include <limits.h>
#define N 65536

static unsigned char mask[N];
static int uf[N], order[N], bucket[N], head[N], tail[N], next[N];
static inline int root(int a){
    while(uf[a]>=0){
        int b=uf[a];
        if(uf[b]>=0) uf[a]=uf[b];
        a=b;
    }
    return a;
}
static inline int block(int a){return (a>>11)*32+((a&255)>>3);}

// Optional record is N-1 triples (p,q,height), an exact fine MST.
// Optional mass accumulates a*b on the last activated pixel of each merge.
int sweep(const int32_t *z, const int32_t *term, int n, int32_t *out,
          int32_t *record, int64_t *mass){
    int lo=z[0], hi=z[0], merges=0;
    for(int i=0;i<N;i++){
        if(z[i]<lo)lo=z[i];
        if(z[i]>hi)hi=z[i];
    }
    if(hi-lo>=N)return -1;
    memset(bucket,0,(hi-lo+1)*sizeof(int));
    for(int i=0;i<N;i++)bucket[z[i]-lo]++;
    int s=0;
    for(int h=0;h<=hi-lo;h++){int t=bucket[h];bucket[h]=s;s+=t;}
    for(int i=0;i<N;i++)order[bucket[z[i]-lo]++]=i;

    memset(head,-1,sizeof(head));
    for(int i=0;i<n;i++){
        head[term[i]]=i;tail[term[i]]=i;next[i]=-1;
        out[i*n+i]=z[term[i]];
    }
    // Backward neighbors include equal heights (stable row-major sort).
    for(int i=256;i<N-256;i++)
        mask[i]=(z[i-256]<=z[i]) | ((z[i+256]<z[i])<<1) |
                (((i&255)!=0 && z[i-1]<=z[i])<<2) |
                (((i&255)!=255 && z[i+1]<z[i])<<3);
    for(int col=0;col<256;col++){
        for(int i=col;i<N;i+=N-256)
            mask[i]=(i>=256 && z[i-256]<=z[i]) | ((i<N-256 && z[i+256]<z[i])<<1) |
                    ((col!=0 && z[i-1]<=z[i])<<2) | ((col!=255 && z[i+1]<z[i])<<3);
    }
    static const int delta[]={-256,256,-1,1};
    for(int k=0;k<N;k++){
        int p=order[k],a=p;
        uf[p]=-1;
        for(unsigned m=mask[p];m;m&=m-1){
            int q=p+delta[__builtin_ctz(m)];
            int b=root(q);
            if(a==b)continue;
            if(record){
                record[3*merges]=p;record[3*merges+1]=q;record[3*merges+2]=z[p];
            }
            if(mass)mass[block(p)]+=(int64_t)uf[a]*uf[b];
            merges++;
            if(uf[a]>uf[b]){int t=a;a=b;b=t;}
            uf[a]+=uf[b];uf[b]=a;
            if(head[b]>=0){
                if(head[a]<0)head[a]=head[b];
                else{
                    for(int i=head[a];i>=0;i=next[i])
                        for(int j=head[b];j>=0;j=next[j])
                            out[i*n+j]=out[j*n+i]=z[p];
                    next[tail[a]]=head[b];
                }
                tail[a]=tail[b];
            }
        }
    }
    return merges;
}

// Binary lifting in a rooted spanning tree. Used for both fine terminal
// distances (at TX) and the decoded 4096-node tree (at RX).
static int first[N], dest[2*N], weight[2*N], link_to[2*N], queue[N], depth[N];
static int up[16][N], peak[16][N];
static inline int larger(int a,int b){return a>b?a:b;}
int paths(int n,const int32_t *edges,int count,const int32_t *pairs,int32_t *out){
    memset(first,-1,n*sizeof(int));
    for(int i=0;i<n-1;i++)for(int d=0;d<2;d++){
        int a=edges[i*3+d],b=edges[i*3+1-d],j=2*i+d;
        dest[j]=b;link_to[j]=first[a];first[a]=j;weight[j]=edges[3*i+2];
    }
    queue[0]=0;int size=1;
    memset(depth,-1,n*sizeof(int));depth[0]=0;peak[0][0]=INT_MIN;up[0][0]=0;
    for(int i=0;i<size;i++){
        int a=queue[i];
        for(int j=first[a];j>=0;j=link_to[j]){
            int b=dest[j];if(depth[b]>=0)continue;
            depth[b]=depth[a]+1;queue[size++]=b;up[0][b]=a;peak[0][b]=weight[j];
        }
    }
    if(size!=n)return -1;
    int levels=1;
    while((1<<levels)<n){
        int k=levels-1;
        for(int i=0;i<n;i++){
            int a=up[k][i];up[k+1][i]=up[k][a];
            peak[k+1][i]=larger(peak[k][i],peak[k][a]);
        }
        levels++;
    }
    for(int i=0;i<count;i++){
        int a=pairs[2*i],b=pairs[2*i+1],v=INT_MIN;
        if(depth[b]>depth[a]){int t=a;a=b;b=t;}
        int gap=depth[a]-depth[b];
        for(int k=0;gap;k++,gap>>=1)if(gap&1){
            v=larger(v,peak[k][a]);a=up[k][a];
        }
        if(a!=b){
            for(int k=levels-1;k>=0;k--)if(up[k][a]!=up[k][b]){
                v=larger(v,larger(peak[k][a],peak[k][b]));
                a=up[k][a];b=up[k][b];
            }
            v=larger(v,larger(peak[0][a],peak[0][b]));
        }
        out[i]=v;
    }
    return 0;
}

void med_decode(int32_t *x){
    for(int i=0;i<N;i++){
        int a=(i&255)?x[i-1]:0,b=i>=256?x[i-256]:0,c=i>=256&&(i&255)?x[i-257]:0;
        int high=larger(a,b),low=a+b-high;
        x[i]+=c>=high?low:c<=low?high:a+b-c;
    }
}
