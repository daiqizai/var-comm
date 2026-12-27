// All elevations have been monotonically mapped to eight threshold bins.
// Bucket Dijkstra on vertex costs. A vertex's first insertion is optimal
// since all incoming steps have the same destination elevation.
#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>
using namespace std;
using U=uint8_t;
constexpr int N=65536;
static thread_local int tags[N], generation;
static thread_local vector<int> buckets[8];
static const int dr[]={0,1,0,-1,1,1,-1,-1}, dc[]={1,0,-1,0,1,-1,1,-1};
extern "C" void solve(int n,const U* z,int m,const int *q,U* out){
    for(int i=0;i<m;i++,q+=4){
        int t=q[0],l=q[1],b=q[2],r=q[3];
        if(++generation==2147483647){fill(tags,tags+N,0);generation=1;}
        for(auto &v:buckets)v.clear();
        for(int x=t;x<b;x++){
            int v=x*n+l;
            tags[v]=generation;
            buckets[z[v]].push_back(v);
        }
        for(int cost=0;cost<8;cost++){
            auto &a=buckets[cost];
            while(!a.empty()){
                int u=a.back(); a.pop_back();
                int y=u%n;
                if(y==r-1){out[i]=cost;goto done;}
                auto push=[&](int v){
                    if(tags[v]!=generation){
                        tags[v]=generation;
                        buckets[max(cost,int(z[v]))].push_back(v);
                    }
                };
                if(u>=(t+1)*n)push(u-n);
                if(u<(b-1)*n)push(u+n);
                if(y>l)push(u-1);
                push(u+1);
            }
        }
        done:;
    }
}
// 0-1 shortest path on the true feasible set. Entry costs zero iff
// the receiver already has the required one-sided bound.
extern "C" int walk(int n,const U* z,const U* known,const int *q,int h,int high,int *out){
    static thread_local int parent[N],dist[N];
    int t=q[0],l=q[1],b=q[2],r=q[3];
    for(int x=t;x<b;x++)fill(dist+x*n+l,dist+x*n+r,N+1);
    deque<int> work;
    auto relax=[&](int v,int prev,int d){
        if((z[v]>h)!=high)return;
        int w=((known[v]>h)!=high);
        if(dist[v]<=d+w)return;
        dist[v]=d+w;parent[v]=prev;
        if(w)work.push_back(v);else work.push_front(v);
    };
    if(high){for(int y=l;y<r;y++)relax(t*n+y,-1,0);}
    else{for(int x=t;x<b;x++)relax(x*n+l,-1,0);}
    while(!work.empty()){
        int u=work.front();work.pop_front();
        int x=u/n,y=u%n;
        if(high ? x==b-1 : y==r-1){
            int len=0;
            for(;u!=-1;u=parent[u])out[len++]=u;
            reverse(out,out+len);
            return len;
        }
        for(int k=0;k<(high?8:4);k++){
            int a=x+dr[k],c=y+dc[k];
            if(a>=t && a<b && c>=l && c<r)relax(a*n+c,u,dist[u]);
        }
    }
    return 0;
}
