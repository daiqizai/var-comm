// Standalone harness. Its only project header is the independent inverse.
#include "receiver.hpp"
#include <chrono>
#include <cassert>
#include <cstring>
using namespace fallback;
using Clock=std::chrono::steady_clock;
extern "C" int validate(int n,int q,const Count* limits,const Byte* decl,const Byte* alt,const Byte* packets,
                        const Byte* restored,const Byte* extra,const int* ranks,Count* timings){
    Model m{q,limits,decl,alt};if(!valid(m))return 1;
    Workspace W;Result out;
    for(int i=0;i<n;i++){
        Byte wire[8];std::memcpy(wire,packets+8*i,8);
        if(receive(m,W,wire,(wire[0]&127)^1,out))return 2;
        auto a=Clock::now();
        bool ok=receive(m,W,wire,wire[0]&127,out);
        auto b=Clock::now();
        timings[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
        if(!ok||out.action!=ranks[i])return 3;
        if(std::memcmp(restored+8*i,out.mandatory,8))return 4;
        if(std::memcmp(extra+2*i,out.record,2))return 5;
    }
    return 0;
}
