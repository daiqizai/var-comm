#include "../follow68/refine.cpp"
#define get get_legacy
#define put put_legacy
#define M RANK_SIZE
#include "../relay69/rank.cpp"
#undef M
#undef put
#undef get
// Known anchor and role on both ends. Class indices refer to the shared receiver ranking.
// Each branch returns all eight ordinary bytes. For a record this additionally returns Z.
static int parse(const B* md,const B* mz,unsigned o,int echo,const B* wire,const U* cuts,int k,B* old,B* bonus){
    if((wire[0]&127)!=echo)return -2;
    if(wire[0]&128){std::memcpy(old,wire,8);return 0;}
    U r=read48(wire+1);
    if(r<cuts[0]){
        if(rx(mz,o,echo,wire,old,bonus)!=1)return -3;
        return -1;
    }
    LegacyRank book;book.start(md,o);
    return decode(book,wire,echo,k,cuts,old);
}
extern "C" int hybrid(int n,const B* md,const B* mz,int k,const U* cuts,const B* x,const B* options,const U* previous,const U* extra,B* wire_out,B* legacy_out,B* bonus_out){
    if(cuts[k-1]!=LIMIT)return 11;
    for(int i=0;i<n;i++,x+=16,wire_out+=8,legacy_out+=8,bonus_out+=2){
        int e=i&127;unsigned o=read16(x);
        LegacyRank b;b.start(md,o);
        U u=b.rank(read16(x+2),read16(x+4),read16(x+6));
        Codec z;z.init(o,mz);U t=z.rank(x);
        if(u!=previous[i]||t!=extra[i])return 12;
        B original[8],tmp[8],tmpz[2];original[0]=e|128;original[7]=x[8];
        std::memcpy(original+1,x+6,2);std::memcpy(original+3,x+2,4);
        int a=options[i];
        if(t<cuts[0]){wire_out[0]=e;put48(wire_out+1,t);wire_out[7]=x[8];a=-1;}
        else{
            if(a>=k||(a&&u>=cuts[a]-cuts[a-1]))return 13;
            encode(original,u,a,cuts,wire_out);
        }
        int j=parse(md,mz,o,e,wire_out,cuts,k,legacy_out,bonus_out);
        if(a!=j||std::memcmp(original,legacy_out,8))return 14;
        if(j<0&&std::memcmp(x+14,bonus_out,2))return 15;
        if(parse(md,mz,o,e^1,wire_out,cuts,k,tmp,tmpz)!=-2)return 16;
    }
    return 0;
}
