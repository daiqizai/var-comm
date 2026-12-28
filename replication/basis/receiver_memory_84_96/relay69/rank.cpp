#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cassert>
#include <array>
using B=uint8_t;
using U=uint64_t;
static constexpr U M=U(1)<<48;
static unsigned get(const B* x){return unsigned(x[0])*256+x[1];}
static void put(B* x,unsigned v){x[0]=B(v>>8);x[1]=B(v);}
struct LegacyRank{
    const B* w[16];int span[17];U count[17][1025];
    void start(const B* model,unsigned o){
        count[16][0]=1;span[16]=0;
        for(int i=15;i>=0;i--){
            w[i]=model+8*(2*i+((o>>(15-i))&1));
            span[i]=span[i+1]+*std::max_element(w[i],w[i]+8); assert(span[i]<=1024);
            std::fill(count[i],count[i]+span[i]+1,U(0));
            for(int j=0;j<8;j++){
                U* row=count[i]+w[i][j];
                for(int k=0;k<=span[i+1];k++)row[k]+=count[i+1][k];
            }
        }
    }
    U num(int i,int j){return (j<0||j>span[i])?0:count[i][j];}
    U rank(unsigned a,unsigned b,unsigned p){
        int cost=0,s[16];
        for(int i=0;i<16;i++){
            int j=15-i;
            s[i]=(((a>>j)&1)<<2)|(((b>>j)&1)<<1)|((p>>j)&1);
            cost+=w[i][s[i]];
        }
        U r=0;
        for(int j=0;j<cost;j++)r+=count[0][j];
        for(int i=0;i<16;i++){
            for(int d=0;d<s[i];d++)r+=num(i+1,cost-w[i][d]);
            cost-=w[i][s[i]];
        }
        assert(r<M&&cost==0);return r;
    }
    void unrank(U r,B* old){
        assert(r<M);
        int t=0;while(t<=span[0]&&r>=count[0][t])r-=count[0][t++];
        assert(t<=span[0]);
        unsigned a=0,b=0,p=0;
        for(int i=0;i<16;i++){
            unsigned j=0;
            for(;j<8;j++){
                U n=num(i+1,t-w[i][j]);
                if(r<n)break;
                r-=n;
            }
            assert(j<8);t-=w[i][j];a=a*2+(j>>2);b=b*2+((j>>1)&1);p=p*2+(j&1);
        }
        assert(t==0&&r==0);put(old+1,p);put(old+3,a);put(old+5,b);
    }
};
static void encode(const B* old,U r,int option,const U* cuts,B* wire){
    if(!option){std::memcpy(wire,old,8);return;}
    U code=cuts[option-1]+r;
    assert(code<cuts[option]);
    wire[0]=old[0]&127;wire[7]=old[7];
    for(int j=6;j>=1;j--){wire[j]=B(code);code>>=8;}
}
static int decode(LegacyRank& book,const B* wire,int echo,int k,const U* cuts,B* old){
    if((wire[0]&127)!=echo)return -1;
    if(wire[0]&128){std::memcpy(old,wire,8);return 0;}
    U code=0;
    for(int j=1;j<=6;j++)code=code*256+wire[j];
    int t=int(std::upper_bound(cuts,cuts+k,code)-cuts);
    if(t<=0||t>=k)return -1;
    old[0]=128|echo;old[7]=wire[7];book.unrank(code-cuts[t-1],old);
    return t;
}
// Each cut allocates a prefix of the ordered legacy triples for an alternative label.
// The receiver gets only the two-byte old anchor, the format, the fixed cuts and the packet.
extern "C" int exercise(int n,const B* model,const B* x,int k,const U* cuts,U* ranks,B* sizes){
    if(k<2||cuts[0]||cuts[k-1]!=M)return -1;
    LegacyRank tx,rx;
    for(int i=0;i<n;i++,x+=16){
        unsigned o=get(x);
        tx.start(model,o);rx.start(model,o);
        U r=tx.rank(get(x+2),get(x+4),get(x+6));
        ranks[i]=r;
        B old[8],wire[8],out[8];int e=i&127;
        old[0]=128|e;put(old+1,get(x+6));put(old+3,get(x+2));put(old+5,get(x+4));old[7]=x[8];
        int a=0;
        for(int j=0;j<k;j++){
            if(j&&r>=cuts[j]-cuts[j-1])continue;
            if(j!=a++)return 1;
            encode(old,r,j,cuts,wire);
            if(decode(rx,wire,e,k,cuts,out)!=j||std::memcmp(old,out,8))return 2;
            if(decode(rx,wire,e^1,k,cuts,out)!=-1)return 3;
        }
        sizes[i]=B(a);
    }
    return 0;
}
extern "C" int boundary(const B* model,int k,const U* cuts){
    LegacyRank rx;
    int n=0;
    for(unsigned o:{0u,1u,43690u,65535u}){
        rx.start(model,o);
        for(int j=1;j<k;j++){
            if(cuts[j]==cuts[j-1])continue;
            for(U r:{cuts[j-1],cuts[j]-1}){
                B wire[8]={41,0,0,0,0,0,0,239},out[8],again[8];U a=r;
                for(int i=6;i>0;i--){wire[i]=B(a);a>>=8;}
                if(decode(rx,wire,41,k,cuts,out)!=j)return -1;
                U u=rx.rank(get(out+3),get(out+5),get(out+1));
                encode(out,u,j,cuts,again);
                if(std::memcmp(wire,again,8))return -2;
                n++;
            }
        }
    }
    return n;
}
