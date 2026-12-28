#include "../strong72/wire.cpp"
// Check a row minimum against every possible 16-bit feature, including ties at the boundary.
extern "C" int verify_min(int n,const B* model,const B* old,const U* expected){
 for(int i=0;i<n;i++){
  const B* input=old+16*i;
  B buf[16]={};std::memcpy(buf,input,9);
  Codec c;c.init(read16(input),model);
  U best=LIMIT;
  for(unsigned z=0;z<65536;z++){put16(buf+14,z);best=std::min(best,c.rank(buf));}
  if(best!=expected[i])return 1;
 }
 return 0;
}
// The receiver sees a physical packet, O and the old seven-bit echo.
// Decode the literal or record or alternative address, then check row ownership from X.
extern "C" int recover_rows(int n,const B* md,const B* mz,int k,const U* cuts,const B* anchor,const B* echo,const B* packet,B* legacy,B* bonus,B* result){
 for(int i=0;i<n;i++,packet+=8,legacy+=8,bonus+=2,result+=2){
  unsigned o=read16(anchor+2*i);
  int j=parse(md,mz,o,echo[i],packet,cuts,k,legacy,bonus);
  if(j < -1)return 1;
  B x[16]={};put16(x,o);
  std::memcpy(x+2,legacy+3,4);std::memcpy(x+6,legacy+1,2);x[8]=legacy[7];
  Codec c;c.init(o,mz);unsigned z=0;
  for(int h=0;h<16;h++){
   int s=sym(x,h)&14;
   z=2*z+unsigned(c.cost[h][s+1]<c.cost[h][s]);
  }
  put16(x+14,z);
  int support=c.rank(x)<cuts[0];
  if((support && j>0)||(!support && j<0))return 2;
  result[0]=B(j+1);result[1]=B(support);
 }
 return 0;
}
