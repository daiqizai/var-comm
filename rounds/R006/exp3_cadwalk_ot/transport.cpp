// Integral successive shortest paths on a complete bipartite transport network.
// Positive flow can only run on tight edges, hence reverse arcs have zero slack.
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
extern "C" int transport(int m, int n, const int* c, int64_t* supply,
                         int64_t* demand, int64_t* flow) {
    vector<int> a(m), b(n), pred(n), origin(m), dist(n), rd(m);
    vector<vector<int>> back(n);
    constexpr int inf=100000000;
    for(int r=0;r<m;r++) {
        while(supply[r]) {
            fill(origin.begin(),origin.end(),-2);
            origin[r]=-1;
            rd[r]=0;
            fill(dist.begin(),dist.end(),inf);
            vector<int> rows{r}, cols, settled(n);
            int j=-1;
            for (size_t k=0;;) {
                while(k<rows.size()) {
                    int i=rows[k++];
                    const int* row=c+i*n;
                    for(int t=0;t<n;t++) {
                        int d=rd[i]+row[t]-a[i]-b[t];
                        if(d<dist[t]) {dist[t]=d; pred[t]=i;}
                    }
                }
                int low=inf; for(int t=0;t<n;t++) low=min(low,static_cast<int>(static_cast<unsigned>(dist[t]) & 0x7fffffff));
                j=find(dist.begin(),dist.end(),low)-dist.begin();
                if(demand[j]) break;
                for(int i:back[j]) if(flow[i*n+j] && origin[i]==-2) {
                    rd[i]=dist[j]; origin[i]=j;
                    rows.push_back(i);
                }
                cols.push_back(j);
                // Negative sentinel disables updates. Scan only unsettled columns.
                settled[j]=dist[j]; dist[j]=-1;
            }
            int best=dist[j];
            for(int i:rows) a[i]+=best-rd[i];
            for(int t:cols) b[t]-=best-settled[t];
            int64_t delta=min(supply[r],demand[j]);
            for(int t=j;pred[t]!=r;) {
                int i=pred[t]; t=origin[i];
                delta=min(delta,flow[i*n+t]);
            }
            supply[r]-=delta; demand[j]-=delta;
            for(int t=j;;) {
                int i=pred[t];
                if(!flow[i*n+t] && find(back[t].begin(),back[t].end(),i)==back[t].end())
                    back[t].push_back(i);
                flow[i*n+t]+=delta;
                if(i==r) break;
                t=origin[i]; flow[i*n+t]-=delta;
            }
        }
    }
    for(int i=0;i<m;i++) for(int j=0;j<n;j++) {
        int slack=c[i*n+j]-a[i]-b[j];
        if(slack<0 || (flow[i*n+j] && slack)) return 1;
    }
    return 0;
}

extern "C" void product(int m,int n,const int* p,const int* q,const double* u,
                        const double* v,int gap,int width,int stride,double* out) {
    for(int k=1;k<gap;k++) for(int i=0;i<m;i++) for(int j=0;j<n;j++) {
        int x=(gap-k)*p[i*2]+k*q[j*2], y=(gap-k)*p[i*2+1]+k*q[j*2+1];
        double dx=double(x%gap)/gap,dy=double(y%gap)/gap;
        auto a=out+k*stride+x/gap*width+y/gap;
        double w=u[i]*v[j];
        a[0]+=w*(1-dx)*(1-dy);
        if(y%gap) a[1]+=w*(1-dx)*dy;
        if(x%gap) {
            a[width]+=w*dx*(1-dy);
            if(y%gap) a[width+1]+=w*dx*dy;
        }
    }
}
