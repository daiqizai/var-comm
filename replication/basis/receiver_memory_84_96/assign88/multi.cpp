#include "../strong72/wire.cpp"
// The action interval selects a cost table. No assumption of monotonic interval widths.
extern "C" int decode_table(int n,const B* tables,const B* joint,int q,const U* cuts,const B* anchor,const B* echo,const B* packets,B* old,B* bonus,B* flags) {
 for(int i=0;i<n;i++,anchor+=2,packets+=8,old+=8,bonus+=2,flags++){
  const U addr=read48(packets+1);
  int j=0;
  if(!(packets[0]&128)&&addr>=cuts[0]){
    j=int(std::upper_bound(cuts,cuts+q,addr)-cuts);
    if(j<1||j>=q)return 1;
  }
  int out=parse(tables+256*std::max(0,j-1),joint,read16(anchor),echo[i],packets,cuts,q,old,bonus);
  if(out< -1 || (j!=0&&out!=j))return 2;
  *flags=B(out+1);
 }
 return 0;
}
extern "C" int get_rank(int n,const B* m,const B* u,U* out){
 LegacyRank c;
 int prev=-1;
 for(int i=0;i<n;i++,u+=16){
   const int o=int(read16(u));
   if(o!=prev){c.start(m,unsigned(o));prev=o;}
   out[i]=c.rank(read16(u+2),read16(u+4),read16(u+6));
 }
 return 0;
}
extern "C" int cut_test(const B* models,int q,const U* cuts){
 for(int j=1;j<q;j++){
  if(cuts[j]==cuts[j-1])continue;
  for(int o:{0,65535})for(int e:{0,127}){
   LegacyRank l;l.start(models+256*(j-1),unsigned(o));
   for(U code:{cuts[j-1],cuts[j]-1}){
    B wire[8]={},old[8]={};
    wire[0]=B(e);put48(wire+1,code);wire[7]=B((13*j)%256);
    if(decode(l,wire,e,q,cuts,old)!=j)return 3;
    if(old[7]!=wire[7]||old[0]!=B(128|e)||l.rank(read16(old+3),read16(old+5),read16(old+1))!=code-cuts[j-1])return 4;
   }
  }
 }
 return 0;
}
