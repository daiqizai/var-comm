// One lossless refinement bit. Only the old O token, the P packet and agreed context are needed for decoding.
#include <array>
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <cstring>
using B=uint8_t; using U=uint64_t;
static constexpr U LIMIT=U(1)<<48;
static constexpr int M=1024;
static unsigned read16(const B *x){return unsigned(x[0])*256+x[1];}
static void put16(B *x,unsigned v){x[0]=v>>8;x[1]=v;}
static U read48(const B* x){U r=0;for(int j=0;j<6;j++)r=r*256+x[j];return r;}
static void put48(B* x,U a){for(int i=5;i>=0;--i){x[i]=B(a);a>>=8;}}
static int sym(const B* data,int i){
  return ((read16(data+2)>>(15-i)&1)<<3)|((read16(data+4)>>(15-i)&1)<<2)|
         ((read16(data+6)>>(15-i)&1)<<1)|(read16(data+14)>>(15-i)&1);
}
struct Codec {
    const B *cost[16];int span[17];U dp[17][M+1];
    void init(unsigned old,const B *model){
        span[16]=0;dp[16][0]=1;
        for(int i=15;i>=0;--i){
            auto c=cost[i]=model+(2*i+(old>>(15-i)&1))*16;
            int m=span[i+1],n=m+*std::max_element(c,c+16);
            assert(n<=M);
            std::fill(dp[i],dp[i]+n+1,U(0));
            for(int a=0;a<16;a++){
                U *dest=dp[i]+c[a];const U *src=dp[i+1];
                for(int k=0;k<=m;k++)dest[k]+=src[k];
            }
            // Trim high-cost suffixes only once LIMIT cheaper suffixes are available.
            U total=0; span[i]=n;
            for(int j=0;j<=n;++j){
                total+=dp[i][j];
                if(total>=LIMIT){span[i]=j;dp[i][j]=LIMIT-(total-dp[i][j]);break;}
            }
        }
    }
    U n(int i,int h){return h<0||h>span[i]?0:dp[i][h];}
    U rank(const B *x){
        int score=0;
        for(int i=0;i<16;i++)score+=cost[i][sym(x,i)];
        if(score>span[0])return LIMIT;
        U r=0;
        for(int j=0;j<score;j++)r+=dp[0][j];
        for(int i=0;i<16;i++){
            int token=sym(x,i);
            for(int a=0;a<token;a++)r+=n(i+1,score-cost[i][a]);
            if(r>=LIMIT)return LIMIT;
            score-=cost[i][token];
            if(score>span[i+1])return LIMIT;
        }
        assert(score==0);
        return r;
    }
    void decode(U r,B* x){
        assert(r<LIMIT);
        int h=0;
        while(h<=span[0]&&r>=dp[0][h]){r-=dp[0][h];h++;}
        assert(h<=span[0]);unsigned a=0,b=0,p=0,z=0;
        for(int i=0;i<16;i++){
            int t=0;for(;t<16;t++){
                U v=n(i+1,h-cost[i][t]);
                if(r<v)break;
                r-=v;
            }
            assert(t<16);
            a=a*2+(t>>3);b=b*2+(t>>2&1);p=p*2+(t>>1&1);z=z*2+(t&1);
            h-=cost[i][t];
        }
        assert(r==0&&!h);
        put16(x+2,a); put16(x+4,b); put16(x+6,p); put16(x+14,z);
    }
};
// data = O,A,B,P,R[6],Z. role order is P then Z regardless of the physical permutation.
extern "C" int tx(const B* model,const B* data,int echo,B* w){
    Codec c;c.init(read16(data),model);
    U r=c.rank(data);
    w[0]=echo&127;w[7]=data[8];
    if(r<LIMIT)put48(w+1,r);
    else {w[0]|=128;std::memcpy(w+1,data+6,2);std::memcpy(w+3,data+2,4);}
    w[8]=echo&127;std::memcpy(w+9,data+14,2);std::memcpy(w+11,data+9,5);
    return r<LIMIT;
}
extern "C" int rx(const B* model,unsigned old,int echo,const B* wireP,B* recovered,B* bonus){
    if((echo&127)!=(wireP[0]&127))return -1;
    if(wireP[0]&128){std::memcpy(recovered,wireP,8);return 0;}
    B x[16]={}; Codec c;c.init(old,model);c.decode(read48(wireP+1),x);
    recovered[0]=wireP[0]|128;recovered[7]=wireP[7];
    std::memcpy(recovered+1,x+6,2);std::memcpy(recovered+3,x+2,4);std::memcpy(bonus,x+14,2);
    return 1;
}
extern "C" int ordinal(const B* model,unsigned old,U r,B* out){
    if(r>=LIMIT)return -1;
    Codec c;c.init(old,model);
    put16(out,old);c.decode(r,out);
    return c.rank(out)==r;
}
extern "C" int many(int n,const B* model,const B* x,U *ratings,bool check){
    for(int i=0;i<n;i++,x+=16){
        B w[16],before[8],bonus[2];
        int hit=tx(model,x,i,w);ratings[i]=hit?read48(w+1):LIMIT;
        if(!check)continue;
        if(rx(model,read16(x),i,w,before,bonus)!=hit)return 1;
        if(hit&&std::memcmp(bonus,x+14,2))return 2;
        if(before[0]!=(128|(i&127))||before[7]!=x[8]||std::memcmp(before+1,x+6,2)||std::memcmp(before+3,x+2,4))return 3;
        if(w[8]!=(i&127)||std::memcmp(w+9,x+14,2)||std::memcmp(w+11,x+9,5))return 4;
        if(rx(model,read16(x),i^1,w,before,bonus)!=-1)return 5;
    }
    return 0;
}
