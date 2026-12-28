// Cache-free packet, fixed role. The decoder has no cache parameter.
#include "strong72/wire.cpp"
#include <vector>
#include <memory>
#include <limits>
#include <cstddef>
struct Tables {
    Codec record;
    std::vector<LegacyRank> alt;
    Tables(const B* mz,const B* models,int q):alt(q-1){
        record.init(0,mz);
        for(int i=0;i<q-1;i++)alt[i].start(models+256*i,0);
    }
};
extern "C" void score_records(int n,const B* model,const B* data,U* ranks,U* lower){
    auto c=std::make_unique<Codec>(); c->init(0,model);
    for(int i=0;i<n;i++,data+=16){
        ranks[i]=c->rank(data);
        B tmp[16];std::memcpy(tmp,data,16);unsigned z=0;
        for(int j=0;j<16;j++){
            int base=sym(data,j)&14;
            z=2*z+(c->cost[j][base+1]<c->cost[j][base]);
        }
        put16(tmp+14,z);lower[i]=c->rank(tmp);assert(lower[i]<=ranks[i]);
    }
}
extern "C" void fallback_ranks(int n,const B* model,const B* data,U* ranks){
    auto c=std::make_unique<LegacyRank>(); c->start(model,0);
    for(int i=0;i<n;i++,data+=16)ranks[i]=c->rank(read16(data+2),read16(data+4),read16(data+6));
}
static int unpack(Tables& t,int q,const U* cuts,const B* wire,unsigned echo,B* old,B* z){
    if((wire[0]&127)!=echo)return -2;
    if(wire[0]&128){std::memcpy(old,wire,8); return 0;}
    const U addr=read48(wire+1);old[0]=128|echo;old[7]=wire[7];
    if(addr<cuts[0]){
        B restored[16]={}; t.record.decode(addr,restored);
        std::memcpy(old+1,restored+6,2);std::memcpy(old+3,restored+2,4);
        std::memcpy(z,restored+14,2);return -1;
    }
    int j=int(std::upper_bound(cuts,cuts+q,addr)-cuts);
    assert(j>0&&j<q);
    t.alt[j-1].unrank(addr-cuts[j-1],old);return j;
}
// -1 = record, 0 = literal, 1 .. q-1 = alternative action rank.
// All ranks are recomputed from the source and all receiver decisions are taken from decoded bytes.
extern "C" void transact(int n,int q,const B* mz,const B* models,const U* cuts,const B* data,const int* send,
                        B* wire,B* old,B* z,int* rank,U* memory){
    auto tx=std::make_unique<Tables>(mz,models,q);
    auto rx=std::make_unique<Tables>(mz,models,q);
    *memory=sizeof(Tables)+(q-1)*sizeof(LegacyRank);
    assert(cuts[q-1]==LIMIT&&std::is_sorted(cuts,cuts+q));
    for(int i=0;i<n;i++,data+=16,wire+=8,old+=8,z+=2){
        const int j=send[i];unsigned e=i&127;
        assert(j>=-1&&j<q);wire[0]=e;wire[7]=data[8];
        if(j==-1){
            U r=tx->record.rank(data);assert(r<cuts[0]);put48(wire+1,r);
        }else if(!j){
            wire[0]|=128;std::memcpy(wire+1,data+6,2);std::memcpy(wire+3,data+2,4);
        }else{
            U r=tx->alt[j-1].rank(read16(data+2),read16(data+4),read16(data+6));
            assert(r<cuts[j]-cuts[j-1]);put48(wire+1,cuts[j-1]+r);
        }
        assert(unpack(*rx,q,cuts,wire,e^1,old,z)==-2);
        rank[i]=unpack(*rx,q,cuts,wire,e,old,z);
        assert(rank[i]==j);
    }
}
