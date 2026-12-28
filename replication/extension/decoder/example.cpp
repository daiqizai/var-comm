// Minimal example using tied zero costs. Cost tables are learned in the packet experiment.
#include "receiver.hpp"
#include <cassert>
#include <iostream>
int main(){
    using namespace fallback;
    Count ends[2]={3*limit/4,limit};
    Byte declaration[256]={},alternative[128]={};
    Model m{2,ends,declaration,alternative};
    Workspace scratch;Result decoded;
    assert(valid(m));
    Byte w[8]={7,0,0,0,0,0,1,35}; // Address 1 is the least significant Z bit.
    assert(receive(m,scratch,w,7,decoded));
    assert(decoded.action==-1&&decoded.record[1]==1&&decoded.mandatory[0]==135&&decoded.mandatory[7]==35);
    assert(!receive(m,scratch,w,6,decoded));
    w[1]=192; // First alternative interval, offset one. P has its low bit set.
    assert(receive(m,scratch,w,7,decoded));
    assert(decoded.action==1&&decoded.mandatory[2]==1);
    w[0]|=128; // Literal branch.
    assert(receive(m,scratch,w,7,decoded));
    assert(decoded.action==0&&decoded.mandatory[1]==192);
    alternative[0]=65;assert(!valid(m));alternative[0]=64;
    ends[0]=limit+1;assert(!valid(m));
    std::cout<<"PASS, workspace = "<<sizeof(scratch)<<" bytes\n";
}
