#pragma once
// Offline, fixed-slot packet inverse. C++17. No cached observation, heap or global state.
// A model is shared by a pair of endpoints. It is fixed before sending a stream.
#include <cstdint>
#include <cstddef>
namespace fallback {
using Byte=std::uint8_t;
using Count=std::uint64_t;
constexpr Count limit=Count(1)<<48;
struct Workspace { Count coefficients[15*64+1]; };
static_assert(sizeof(Workspace)==7688,"Unexpected count representation");
struct Model {
    int actions;                // 2..19
    const Count* ends;          // cumulative exclusive ends, length actions
    const Byte* declarations;   // row-major [16][16]
    const Byte* alternatives;   // row-major [actions-1][16][8]
};
struct Result {
    Byte mandatory[8];
    Byte record[2];             // meaningful only for action == -1
    int action;                 // -1 record, 0 default, positive values index the old order
};
inline bool valid(const Model& x) {
    if(x.actions<2||x.actions>19||!x.ends||!x.declarations||!x.alternatives)return false;
    if(x.ends[x.actions-1]!=limit)return false;
    for(int j=1;j<x.actions;j++)if(x.ends[j]<x.ends[j-1])return false;
    for(int j=0;j<256;j++)if(x.declarations[j]>64)return false;
    for(int j=0;j<128*(x.actions-1);j++)if(x.alternatives[j]>64)return false;
    return true;
}
namespace implementation {
template<int A>
struct Factor {
    int offset[A],distinct[A],multiplicity[A],length,degree;
    explicit Factor(const Byte* row):length(0),degree(0) {
        int minimum=row[0];
        for(int i=1;i<A;i++)if(row[i]<minimum)minimum=row[i];
        for(int i=0;i<A;i++){
            int s=row[i]-minimum;offset[i]=s;
            if(s>degree)degree=s;
            int j=0;while(j<length&&distinct[j]!=s)++j;
            if(j==length){distinct[length]=s;multiplicity[length++]=0;}
            ++multiplicity[j];
        }
    }
    void multiply(Count* c,int& size) const {
        // Descending order keeps the lower coefficients of the old product intact.
        for(int k=size+degree;k>=0;--k){
            Count z=0;
            for(int i=0;i<length;i++){
                int j=k-distinct[i];
                if(j>=0&&j<=size)z+=c[j]*multiplicity[i];
            }
            c[k]=z;
        }
        size+=degree;
    }
    bool divide(Count* c,int& size) const {
        // Ascending order replaces a product by its quotient in the same array.
        int constant=0;
        for(int i=0;i<length;i++)if(!distinct[i])constant=multiplicity[i];
        if(!constant||size<degree)return false;
        size-=degree;
        for(int k=0;k<=size;++k){
            Count z=c[k];
            for(int i=0;i<length;i++)if(distinct[i]&&distinct[i]<=k){
                Count sub=c[k-distinct[i]]*multiplicity[i];
                if(sub>z)return false;
                z-=sub;
            }
            if(z%constant)return false;
            c[k]=z/constant;
        }
        return true;
    }
};
template<int A>
inline bool invert(const Byte* model, Count r, Workspace& w, Byte* symbols){
    Count* c=w.coefficients;c[0]=1;int span=0;
    // Fifteen factors have at most 16^15 terms, counting multiplicities.
    for(int i=15;i>=1;--i)Factor<A>(model+i*A).multiply(c,span);
    Factor<A> first(model);
    bool found=false;int total=0;
    // First locate the cost shell. Never add up 16^16 possibilities.
    for(int k=0;k<=span+first.degree&&!found;k++){
        Count remaining=r;
        for(int a=0;a<A;a++){
            const int j=k-first.offset[a];
            if(j<0||j>span)continue;
            if(c[j]>remaining){found=true;total=k;break;}
            remaining-=c[j];
        }
        if(!found)r=remaining;
    }
    if(!found)return false;
    for(int step=0;step<16;step++){
        Factor<A> row(model+step*A);
        if(step&&!row.divide(c,span))return false;
        bool chosen=false;
        for(int a=0;a<A;a++){
            const int j=total-row.offset[a];
            if(j<0||j>span)continue;
            if(c[j]>r){symbols[step]=Byte(a);total=j;chosen=true;break;}
            r-=c[j];
        }
        if(!chosen)return false;
    }
    return !total&&!r;
}
inline void store(Byte* x,unsigned k){x[0]=Byte(k>>8);x[1]=Byte(k);}
} // namespace implementation
// Validate the model once with valid() before invoking this function. A false
// result means discard the output. The echo is a sequence check, not integrity protection.
inline bool receive(const Model& m,Workspace& workspace,const Byte (&wire)[8],unsigned echo,Result& result){
    if((wire[0]&127)!=echo)return false;
    result.record[0]=0;result.record[1]=0;
    if(wire[0]&128){
        for(int k=0;k<8;k++)result.mandatory[k]=wire[k];
        result.action=0;
        return true;
    }
    Count addr=0;
    for(int k=1;k<=6;k++)addr=addr*256+wire[k];
    int j=0;while(j<m.actions&&addr>=m.ends[j])++j;
    if(j==m.actions)return false;
    Byte symbols[16];
    if(!j){
        if(!implementation::invert<16>(m.declarations,addr,workspace,symbols))return false;
    }else{
        if(!implementation::invert<8>(m.alternatives+128*(j-1),addr-m.ends[j-1],workspace,symbols))return false;
    }
    unsigned a=0,b=0,p=0,z=0;
    for(Byte symbol:symbols){
        unsigned x=j?symbol:(symbol>>1);
        a=2*a+(x>>2); b=2*b+((x>>1)&1); p=2*p+(x&1);
        if(!j)z=2*z+(symbol&1);
    }
    result.mandatory[0]=Byte(128|echo);result.mandatory[7]=wire[7];
    implementation::store(result.mandatory+1,p);implementation::store(result.mandatory+3,a);
    implementation::store(result.mandatory+5,b);implementation::store(result.record,z);
    result.action=j?j:-1;
    return true;
}
} // namespace fallback
