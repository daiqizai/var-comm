// Shared model, role, echo, and ordered action lists are inputs to this path.
#include "../strong72/wire.cpp"
#include <chrono>
using Clock = std::chrono::steady_clock;
static int recover(const B* model,const B* joint,int q,const U* cuts,unsigned o,int e,const B* w,B* old,B* bonus) {
    int j=(w[0]&128)?0:int(std::upper_bound(cuts,cuts+q,read48(w+1))-cuts);
    assert(j>=0&&j<q);
    return parse(model+256*std::max(0,j-1),joint,o,e,w,cuts,q,old,bonus);
}
static int pack(const B* model,const B* joint,int q,const U* cuts,const B* x,const B* seq,int e,B* wire) {
    unsigned o=read16(x);
    Codec c;c.init(o,joint);
    U r=c.rank(x);wire[0]=B(e);wire[7]=x[8];
    if(r<cuts[0]) {put48(wire+1,r);return -1;}
    LegacyRank l;
    for(int i=0;i<q;i++){
        int j=seq[i];assert(j>=0&&j<q);
        if(!j)break;
        if(cuts[j]==cuts[j-1])continue;
        l.start(model+256*(j-1),o);
        U u=l.rank(read16(x+2),read16(x+4),read16(x+6));
        if(u<cuts[j]-cuts[j-1]){put48(wire+1,cuts[j-1]+u);return j;}
    }
    wire[0]=B(e|128);std::memcpy(wire+1,x+6,2);std::memcpy(wire+3,x+2,4);return 0;
}
static bool match(const B* old,const B* x,int e) {
    return old[0]==B(e|128)&&old[7]==x[8]&&!std::memcmp(old+1,x+6,2)&&!std::memcmp(old+3,x+2,4);
}
extern "C" void bench(int n,int rep,int q,const B* model,const B* joint,const U* cuts,const B* x,const B* seq,const int* opt,const B* flip,U* time,B* stats,U* workspace) {
   workspace[0]=sizeof(Codec)+sizeof(LegacyRank);workspace[1]=std::max(sizeof(Codec),sizeof(LegacyRank));
   B wire[8],old[8],bonus[2];
   for(int r=-1;r<rep;r++)for(int i=0;i<n;i++){
      const B* v=x+i*16;
      unsigned a=read16(v);int e=i&127;
      auto t0=Clock::now();
      int k=pack(model,joint,q,cuts,v,seq+i*q,e,wire);
      auto t1=Clock::now();
      int j=recover(model,joint,q,cuts,a,e,wire,old,bonus);
      auto t2=Clock::now();
      assert(k==opt[i]&&k==j&&match(old,v,e)&&(k!=-1||!std::memcmp(bonus,v+14,2)));
      if(r<0){
          assert(recover(model,joint,q,cuts,a,e^1,wire,old,bonus)==-2);
          unsigned wrong=a^(1u<<flip[i]); // exactly one random bit changed in the side information
          int stale=recover(model,joint,q,cuts,wrong,e,wire,old,bonus);
          assert(stale==k);
          stats[i*4]=B(j!=0);stats[i*4+1]=B(j==-1);
          stats[i*4+2]=B(!match(old,v,e));stats[i*4+3]=B(j==-1&&std::memcmp(bonus,v+14,2));
          assert(__builtin_parity(wrong)!=__builtin_parity(a));
      }else{
          time[2*(r*n+i)]=std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count();
          time[2*(r*n+i)+1]=std::chrono::duration_cast<std::chrono::nanoseconds>(t2-t1).count();
      }
   }
}
